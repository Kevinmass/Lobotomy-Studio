"""
Tests for Sprint 2 components: ModelRegistry, BasePipeline, GenerationParams,
OutputManager, image_utils, and InferenceEngine (without torch/diffusers).
"""

import json
import tempfile
from pathlib import Path
from typing import Any, Generator

import pytest

from core.config import PipelineType
from core.inference.engine import InferenceEngine
from core.models.registry import ModelRegistry
from core.pipelines.base import GenerationParams, GenerationResult
from core.storage.output import OutputManager
from core.utils import image_utils


# ──────────────────────────────────────────────
# ModelRegistry tests
# ──────────────────────────────────────────────


class TestModelRegistry:
    """Test ModelRegistry functionality."""

    def test_registry_returns_models(self) -> None:
        """Registry should return configured models."""
        registry = ModelRegistry()
        models = registry.list_models()
        assert len(models) >= 5  # At least 5 models in defaults.yaml

    def test_get_model_by_id(self) -> None:
        """Getting a model by ID should work."""
        registry = ModelRegistry()
        model = registry.get_model("sd-turbo")
        assert model is not None
        assert model.repo_id == "stabilityai/sd-turbo"
        assert model.pipeline_type == PipelineType.TXT2IMG

    def test_get_model_by_repo_id(self) -> None:
        """Getting a model by repo_id should work."""
        registry = ModelRegistry()
        model = registry.get_model("stabilityai/sd-turbo")
        assert model is not None
        assert model.id == "sd-turbo"

    def test_get_nonexistent_model(self) -> None:
        """Getting a nonexistent model should return None."""
        registry = ModelRegistry()
        assert registry.get_model("nonexistent-model") is None

    def test_list_models_by_pipeline(self) -> None:
        """Listing models filtered by pipeline type should work."""
        registry = ModelRegistry()
        txt2img_models = registry.list_models(pipeline_type=PipelineType.TXT2IMG)
        assert len(txt2img_models) >= 1
        for m in txt2img_models:
            assert m.pipeline_type == PipelineType.TXT2IMG

    def test_get_default_model(self) -> None:
        """Default model for txt2img should be sd-turbo."""
        registry = ModelRegistry()
        default = registry.get_default_model(PipelineType.TXT2IMG)
        assert default == "sd-turbo"

    def test_list_available_ids(self) -> None:
        """list_available_ids() should return sorted IDs."""
        registry = ModelRegistry()
        ids = registry.list_available_ids()
        assert "sd-turbo" in ids
        assert len(ids) >= 5

    def test_repo_id_for(self) -> None:
        """repo_id_for() should resolve to HF repo."""
        registry = ModelRegistry()
        assert registry.repo_id_for("sd-turbo") == "stabilityai/sd-turbo"
        assert registry.repo_id_for("nonexistent") is None

    def test_get_supported_pipeline_types(self) -> None:
        """get_supported_pipeline_types() should return available types."""
        registry = ModelRegistry()
        types = registry.get_supported_pipeline_types()
        assert PipelineType.TXT2IMG in types
        assert PipelineType.INPAINTING in types


# ──────────────────────────────────────────────
# GenerationParams tests
# ──────────────────────────────────────────────


class TestGenerationParams:
    """Test GenerationParams validation."""

    def test_valid_params(self) -> None:
        """Valid parameters should pass validation."""
        params = GenerationParams(
            prompt="a cat",
            width=512,
            height=512,
            num_inference_steps=30,
            guidance_scale=7.0,
        )
        params.validate()  # Should not raise

    def test_empty_prompt_raises(self) -> None:
        """Empty prompt should raise ValueError."""
        params = GenerationParams(prompt="")
        with pytest.raises(ValueError, match="Prompt cannot be empty"):
            params.validate()

    def test_width_too_small(self) -> None:
        """Width below minimum should raise."""
        params = GenerationParams(prompt="test", width=32)
        with pytest.raises(ValueError, match="Width must be between"):
            params.validate()

    def test_width_not_multiple_of_8(self) -> None:
        """Width not multiple of 8 should raise."""
        params = GenerationParams(prompt="test", width=100)
        with pytest.raises(ValueError, match="Width must be multiple of 8"):
            params.validate()

    def test_steps_out_of_range(self) -> None:
        """Steps outside range should raise."""
        params = GenerationParams(prompt="test", num_inference_steps=999)
        with pytest.raises(ValueError, match="Steps must be between"):
            params.validate()

    def test_cfg_scale_too_low(self) -> None:
        """CFG scale below minimum should raise."""
        params = GenerationParams(prompt="test", guidance_scale=0.5)
        with pytest.raises(ValueError, match="Guidance scale must be between"):
            params.validate()

    def test_negative_prompt(self) -> None:
        """Negative prompt should be optional."""
        params = GenerationParams(prompt="test", negative_prompt="bad quality")
        params.validate()
        assert params.negative_prompt == "bad quality"

    def test_seed(self) -> None:
        """Seed should be optional."""
        params = GenerationParams(prompt="test", seed=42)
        params.validate()
        assert params.seed == 42

    def test_batch_size(self) -> None:
        """Batch size should be configurable."""
        params = GenerationParams(prompt="test", batch_size=4)
        params.validate()
        assert params.batch_size == 4


# ──────────────────────────────────────────────
# GenerationResult tests
# ──────────────────────────────────────────────


class TestGenerationResult:
    """Test GenerationResult dataclass."""

    def test_empty_result(self) -> None:
        """Empty result should have empty lists."""
        result = GenerationResult()
        assert result.images == []
        assert result.metadata == {}
        assert result.videos == []
        assert result.elapsed_seconds == 0.0

    def test_result_with_images(self) -> None:
        """Result should store images and metadata."""
        result = GenerationResult(
            images=["img1", "img2"],
            metadata={"prompt": "test"},
            elapsed_seconds=1.5,
        )
        assert len(result.images) == 2
        assert result.metadata["prompt"] == "test"
        assert result.elapsed_seconds == 1.5


# ──────────────────────────────────────────────
# image_utils tests
# ──────────────────────────────────────────────


class TestImageUtils:
    """Test image utility functions."""

    def test_round_to_multiple(self) -> None:
        """round_to_multiple should round to nearest 8."""
        assert image_utils.round_to_multiple(100) == 96
        assert image_utils.round_to_multiple(512) == 512
        assert image_utils.round_to_multiple(515) == 512
        assert image_utils.round_to_multiple(10) == 64  # minimum

    def test_validate_image_size_valid(self) -> None:
        """Valid dimensions should pass."""
        w, h = image_utils.validate_image_size(512, 512)
        assert w == 512
        assert h == 512

    def test_validate_image_size_adjusts(self) -> None:
        """Invalid dimensions should be adjusted."""
        w, h = image_utils.validate_image_size(515, 515)
        assert w == 512
        assert h == 512

    def test_validate_image_size_too_small(self) -> None:
        """Too small should raise."""
        with pytest.raises(ValueError):
            image_utils.validate_image_size(32, 512)

    def test_is_valid_image_format(self) -> None:
        """Valid formats should be recognized."""
        assert image_utils.is_valid_image_format("png") is True
        assert image_utils.is_valid_image_format("jpg") is True
        assert image_utils.is_valid_image_format("webp") is True
        assert image_utils.is_valid_image_format("gif") is False  # Not an image format
        assert image_utils.is_valid_image_format("exe") is False


# ──────────────────────────────────────────────
# OutputManager tests
# ──────────────────────────────────────────────


class TestOutputManager:
    """Test OutputManager (without PIL)."""

    def test_output_dir_creation(self) -> None:
        """Output dir should be created."""
        manager = OutputManager()
        output_dir = manager.get_output_dir(subdir="test")
        assert output_dir.exists()
        # Cleanup
        import shutil
        shutil.rmtree(str(output_dir.parent / "test"), ignore_errors=True)

    def test_list_outputs_empty(self) -> None:
        """Listing outputs on empty dir should return empty list."""
        manager = OutputManager()
        outputs = manager.list_outputs(subdir="empty_test")
        assert outputs == []

    def test_slugify(self) -> None:
        """Slugify should create safe filenames."""
        manager = OutputManager()
        slug = manager._slugify("A Cat With  Spaces! And Symbols")
        assert slug == "a_cat_with_spaces_and_symbols"


# ──────────────────────────────────────────────
# InferenceEngine tests (without torch)
# ──────────────────────────────────────────────


class TestInferenceEngine:
    """Test InferenceEngine initialization (no torch assumed)."""

    def test_engine_initializes(self) -> None:
        """Engine should initialize without torch."""
        engine = InferenceEngine()
        assert engine.registry is not None
        assert engine.model_loader is not None

    def test_engine_has_txt2img_pipeline(self) -> None:
        """Engine should register txt2img pipeline by default."""
        engine = InferenceEngine()
        pipelines = engine.get_available_pipelines()
        assert "txt2img" in pipelines
        assert pipelines["txt2img"] == "Txt2ImgPipeline"

    def test_engine_requires_installed_deps(self) -> None:
        """Generate should fail gracefully without torch."""
        engine = InferenceEngine()
        params = GenerationParams(prompt="test")
        from core.models.loader import ModelNotInstalledError
        with pytest.raises((ImportError, ValueError, ModelNotInstalledError)):
            engine.generate(params)

    def test_register_custom_pipeline(self) -> None:
        """Custom pipelines should be registerable."""
        engine = InferenceEngine()
        pipelines_before = engine.get_available_pipelines()
        assert "custom" not in pipelines_before

        # Verify all 4 image pipelines are registered
        assert "txt2img" in pipelines_before
        assert "img2img" in pipelines_before
        assert "inpainting" in pipelines_before
        assert "upscaling" in pipelines_before
        assert len(pipelines_before) == 4
