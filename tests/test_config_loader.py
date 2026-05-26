"""
Tests for the ConfigLoader module.

Verifies:
- Loading defaults.yaml
- ConfigLoader singleton (get_default_config)
- YAML/JSON file loading
- Deep merge behavior
- Environment variable substitution
- get() dot-notation accessor
- Validation error handling
"""

import json
import os
import tempfile
from pathlib import Path
from typing import Generator

import pytest
import yaml

from core.config import (
    AppConfig,
    ConfigLoader,
    DeviceType,
    DType,
    LogLevel,
    PipelineType,
    get_default_config,
    reset_default_config,
)
from core.config.schema import HardwareConfig, ImagePipelineConfig


# ──────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────


@pytest.fixture(autouse=True)
def reset_config() -> Generator[None, None, None]:
    """Reset the default config singleton before and after each test."""
    reset_default_config()
    yield
    reset_default_config()


@pytest.fixture
def temp_yaml() -> Generator[Path, None, None]:
    """Create a temporary YAML file for testing."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, encoding="utf-8"
    ) as f:
        yaml.dump({"app_name": "Test App", "hardware": {"device": "cpu"}}, f)
        path = Path(f.name)
    yield path
    if path.exists():
        path.unlink()


@pytest.fixture
def temp_json() -> Generator[Path, None, None]:
    """Create a temporary JSON file for testing."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    ) as f:
        json.dump({"app_name": "JSON App", "hardware": {"dtype": "fp32"}}, f)
        path = Path(f.name)
    yield path
    if path.exists():
        path.unlink()


@pytest.fixture
def temp_env_file() -> Generator[Path, None, None]:
    """Create a temporary .env file for testing."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".env", delete=False, encoding="utf-8"
    ) as f:
        f.write("AI_STUDIO_DEFAULT_MODEL=custom-model\n")
        f.write("AI_STUDIO_LOG_LEVEL=DEBUG\n")
        path = Path(f.name)
    yield path
    if path.exists():
        path.unlink()


# ──────────────────────────────────────────────
# Default config loading
# ──────────────────────────────────────────────


class TestDefaultConfig:
    """Test that loading defaults works correctly."""

    def test_get_default_config_returns_appconfig(self) -> None:
        """get_default_config should return a validated AppConfig."""
        config = get_default_config()
        assert isinstance(config, AppConfig)
        assert config.app_name == "AI Studio Local"
        assert config.version == "0.1.0"

    def test_default_hardware_config(self) -> None:
        """Default hardware config should be 'auto' device with fp16."""
        config = get_default_config()
        hw = config.hardware
        assert isinstance(hw, HardwareConfig)
        assert hw.device == DeviceType.AUTO
        assert hw.dtype == DType.FP16
        assert hw.enable_cpu_offload is False
        assert hw.enable_attention_slicing is False

    def test_default_image_pipeline(self) -> None:
        """Default image pipeline config should have reasonable defaults."""
        config = get_default_config()
        img = config.image_pipeline
        assert isinstance(img, ImagePipelineConfig)
        assert img.default_steps == 30
        assert img.default_cfg_scale == 7.0
        assert img.default_width == 512
        assert img.default_height == 512
        assert img.enable_safety_checker is False

    def test_default_models_loaded(self) -> None:
        """Default models should be loaded from defaults.yaml."""
        config = get_default_config()
        assert len(config.models) > 0
        # Check sd-turbo is the default txt2img model
        sd_turbo = next((m for m in config.models if m.id == "sd-turbo"), None)
        assert sd_turbo is not None
        assert sd_turbo.repo_id == "stabilityai/sd-turbo"
        assert sd_turbo.pipeline_type == PipelineType.TXT2IMG
        assert sd_turbo.default is True

    def test_singleton_behavior(self) -> None:
        """get_default_config should return the same instance."""
        c1 = get_default_config()
        c2 = get_default_config()
        assert c1 is c2

    def test_reset_singleton(self) -> None:
        """reset_default_config should create a new instance on next call."""
        c1 = get_default_config()
        reset_default_config()
        c2 = get_default_config()
        assert c1 is not c2


# ──────────────────────────────────────────────
# Custom config paths
# ──────────────────────────────────────────────


class TestCustomConfig:
    """Test loading from custom config files."""

    def test_load_yaml_override(self, temp_yaml: Path) -> None:
        """Loading a YAML file should override defaults."""
        loader = ConfigLoader(config_path=str(temp_yaml))
        assert loader.config.app_name == "Test App"
        assert loader.config.hardware.device == DeviceType.CPU

    def test_load_json_override(self, temp_json: Path) -> None:
        """Loading a JSON file should override defaults."""
        loader = ConfigLoader(config_path=str(temp_json))
        assert loader.config.app_name == "JSON App"
        assert loader.config.hardware.dtype == DType.FP32

    def test_merge_deep(self, temp_yaml: Path) -> None:
        """Deep merge should preserve defaults for unspecified keys."""
        loader = ConfigLoader(config_path=str(temp_yaml))
        # We only overrode app_name and hardware.device
        # The rest should come from defaults
        assert loader.config.hardware.dtype == DType.FP16  # from defaults
        assert loader.config.image_pipeline.default_steps == 30  # from defaults

    def test_nonexistent_config_path(self) -> None:
        """A non-existent config path should silently fall back to defaults."""
        loader = ConfigLoader(config_path="/nonexistent/path/config.yaml")
        config = loader.config
        assert config.app_name == "AI Studio Local"

    def test_invalid_yaml(self) -> None:
        """Malformed YAML should raise an error."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False, encoding="utf-8"
        ) as f:
            f.write("invalid: [yaml: garbage\n  broken")
            path = f.name
        try:
            with pytest.raises(yaml.YAMLError):
                ConfigLoader(config_path=path)
        finally:
            if Path(path).exists():
                Path(path).unlink()

    def test_unsupported_format(self) -> None:
        """Unsupported file formats should raise ValueError."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".toml", delete=False, encoding="utf-8"
        ) as f:
            f.write("[tool]\nkey = 'value'")
            path = f.name
        try:
            with pytest.raises(ValueError, match="Unsupported config file format"):
                ConfigLoader(config_path=path)
        finally:
            if Path(path).exists():
                Path(path).unlink()


# ──────────────────────────────────────────────
# Environment variable substitution
# ──────────────────────────────────────────────


class TestEnvVarSubstitution:
    """Test environment variable substitution in config values."""

    def test_env_substitution(self) -> None:
        """${VAR_NAME} in YAML should be replaced with env var value."""
        os.environ["AI_STUDIO_TEST_VALUE"] = "test-env-app"
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".yaml", delete=False, encoding="utf-8"
            ) as f:
                yaml.dump(
                    {"app_name": "${AI_STUDIO_TEST_VALUE}"},
                    f,
                )
                path = f.name
            try:
                loader = ConfigLoader(config_path=path, load_env=True)
                assert loader.config.app_name == "test-env-app"
            finally:
                if Path(path).exists():
                    Path(path).unlink()
        finally:
            del os.environ["AI_STUDIO_TEST_VALUE"]

    def test_env_substitution_missing_var(self) -> None:
        """A missing env var should keep the placeholder unchanged."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False, encoding="utf-8"
        ) as f:
            yaml.dump(
                {"app_name": "${NONEXISTENT_VAR_12345}"},
                f,
            )
            path = f.name
        try:
            loader = ConfigLoader(config_path=path, load_env=True)
            # Should keep the original placeholder if not found
            assert "${NONEXISTENT_VAR_12345}" in loader.config.app_name
        finally:
            if Path(path).exists():
                Path(path).unlink()

    def test_env_file_loading(self, temp_env_file: Path) -> None:
        """Variables from .env file should be available for substitution."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False, encoding="utf-8"
        ) as f:
            yaml.dump(
                {
                    "app_name": "${AI_STUDIO_DEFAULT_MODEL}",
                    "logging": {"level": "${AI_STUDIO_LOG_LEVEL}"},
                },
                f,
            )
            path = f.name
        try:
            loader = ConfigLoader(
                config_path=path, env_file=str(temp_env_file), load_env=True
            )
            assert loader.config.app_name == "custom-model"
            assert loader.config.logging.level == LogLevel.DEBUG
        finally:
            if Path(path).exists():
                Path(path).unlink()


# ──────────────────────────────────────────────
# ConfigLoader.get() accessor
# ──────────────────────────────────────────────


class TestGetAccessor:
    """Test the ConfigLoader.get() dot-notation accessor."""

    def test_get_simple_key(self) -> None:
        """get() should return top-level values."""
        loader = ConfigLoader()
        assert loader.get("app_name") == "AI Studio Local"

    def test_get_nested_key(self) -> None:
        """get() should support dot-separated nested keys."""
        loader = ConfigLoader()
        assert loader.get("hardware.device") == "auto"
        assert loader.get("image_pipeline.default_steps") == 30

    def test_get_default_value(self) -> None:
        """get() should return default for missing keys."""
        loader = ConfigLoader()
        assert loader.get("nonexistent.key", "fallback") == "fallback"
        assert loader.get("hardware.nonexistent", 42) == 42

    def test_get_nonexistent_key_no_default(self) -> None:
        """get() should return None for missing keys without default."""
        loader = ConfigLoader()
        assert loader.get("nonexistent") is None


# ──────────────────────────────────────────────
# AppConfig validation
# ──────────────────────────────────────────────


class TestValidation:
    """Test Pydantic validation of configuration."""

    def test_invalid_device_type(self) -> None:
        """An invalid device type should raise validation error."""
        with pytest.raises(Exception):
            AppConfig.model_validate(
                {"hardware": {"device": "invalid_device"}}
            )

    def test_invalid_dtype(self) -> None:
        """An invalid dtype should raise validation error."""
        with pytest.raises(Exception):
            AppConfig.model_validate({"hardware": {"dtype": "invalid"}})

    def test_steps_out_of_range(self) -> None:
        """Steps outside valid range should raise validation error."""
        with pytest.raises(Exception):
            AppConfig.model_validate(
                {"image_pipeline": {"default_steps": 999}}
            )

    def test_negative_cfg_scale(self) -> None:
        """Negative CFG scale should raise validation error."""
        with pytest.raises(Exception):
            AppConfig.model_validate(
                {"image_pipeline": {"default_cfg_scale": -1.0}}
            )

    def test_empty_app_name(self) -> None:
        """Empty app_name should raise validation error."""
        with pytest.raises(Exception, match="app_name must not be empty"):
            AppConfig.model_validate({"app_name": "   "})


# ──────────────────────────────────────────────
# Raw config access
# ──────────────────────────────────────────────


class TestRawConfig:
    """Test access to raw (unvalidated) config dict."""

    def test_raw_returns_dict(self) -> None:
        """raw property should return a dict."""
        loader = ConfigLoader()
        raw = loader.raw
        assert isinstance(raw, dict)

    def test_raw_is_copy(self) -> None:
        """raw property should return a copy, not the internal dict."""
        loader = ConfigLoader()
        raw = loader.raw
        raw["app_name"] = "Hacked"
        assert loader.config.app_name != "Hacked"

    def test_raw_has_all_keys(self) -> None:
        """Raw config should contain all expected top-level keys."""
        loader = ConfigLoader()
        raw = loader.raw
        assert "hardware" in raw
        assert "models" in raw
        assert "image_pipeline" in raw
        assert "storage" in raw
        assert "logging" in raw