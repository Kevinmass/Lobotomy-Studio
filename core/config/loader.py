"""
Configuration loader for AI Studio Local.

Handles:
- Loading YAML/JSON configuration files
- Merging multiple config layers (defaults → file → env)
- Validation against Pydantic schema (AppConfig)
- Environment variable substitution (${VAR_NAME} or $VAR_NAME)
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from dotenv import load_dotenv

from core.config.schema import AppConfig

# Regex to find ${VAR_NAME} or $VAR_NAME patterns
_ENV_VAR_PATTERN = re.compile(r"\$\{([^}]+)\}|\$([a-zA-Z_][a-zA-Z0-9_]*)")

# Module-level singleton instance
_default_loader: Optional["ConfigLoader"] = None


def _replace_env_vars(value: str, env: Dict[str, str]) -> str:
    """Replace environment variable references in a string.

    Supports:
      - ${VAR_NAME}
      - $VAR_NAME

    Args:
        value: String potentially containing env var references.
        env: Dictionary of environment variables.

    Returns:
        String with env vars substituted.
    """

    def _replacer(match: re.Match) -> str:
        var_name = match.group(1) or match.group(2)
        return env.get(var_name, match.group(0))

    return _ENV_VAR_PATTERN.sub(_replacer, value)


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Deep merge two dictionaries (override into base).

    Args:
        base: Base dictionary.
        override: Override dictionary (takes precedence).

    Returns:
        New merged dictionary.
    """
    merged = base.copy()
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _walk_and_substitute(
    data: Any,
    env: Dict[str, str],
) -> Any:
    """Recursively walk through a data structure and substitute env vars in strings.

    Args:
        data: Data structure (dict, list, str, etc.).
        env: Environment variables dictionary.

    Returns:
        Data structure with env vars substituted.
    """
    if isinstance(data, str):
        return _replace_env_vars(data, env)
    elif isinstance(data, dict):
        return {key: _walk_and_substitute(value, env) for key, value in data.items()}
    elif isinstance(data, list):
        return [_walk_and_substitute(item, env) for item in data]
    return data


def get_default_config() -> AppConfig:
    """Get or create the default (singleton) ConfigLoader instance.

    Returns:
        The loaded AppConfig from the default loader.
    """
    global _default_loader
    if _default_loader is None:
        _default_loader = ConfigLoader()
    return _default_loader.config


def reset_default_config() -> None:
    """Reset the default config singleton (useful for testing)."""
    global _default_loader
    _default_loader = None


class ConfigLoader:
    """Loads, validates, and provides access to application configuration.

    Loading order (each layer overrides the previous):
      1. Built-in defaults (from defaults.yaml)
      2. File-based config (optional YAML/JSON path)
      3. Environment variables (.env file and system env)
    """

    def __init__(
        self,
        config_path: Optional[str] = None,
        defaults_path: Optional[str] = None,
        env_file: Optional[str] = None,
        load_env: bool = True,
    ) -> None:
        """Initialize the ConfigLoader.

        Args:
            config_path: Path to a user config file (YAML or JSON).
            defaults_path: Path to the defaults YAML file.
                          If None, uses the package's defaults.yaml.
            env_file: Path to .env file. If None, looks for .env in CWD.
            load_env: Whether to load environment variables from .env file.
        """
        self._raw_config: Dict[str, Any] = {}
        self._config: Optional[AppConfig] = None

        # Resolve defaults path
        if defaults_path is None:
            defaults_path = str(
                Path(__file__).resolve().parent / "defaults.yaml"
            )

        self._defaults_path = defaults_path
        self._config_path = config_path
        self._env_file = env_file
        self._load_env = load_env

        # Load the configuration
        self.reload()

    # ──────────────────────────────────────────
    # Public properties
    # ──────────────────────────────────────────

    @property
    def config(self) -> AppConfig:
        """Get the validated AppConfig."""
        if self._config is None:
            raise RuntimeError(
                "Config not loaded. Call reload() or check initialization."
            )
        return self._config

    @property
    def raw(self) -> Dict[str, Any]:
        """Get the raw (unvalidated) merged config dictionary."""
        return self._raw_config.copy()

    # ──────────────────────────────────────────
    # Loading logic
    # ──────────────────────────────────────────

    def reload(self) -> None:
        """Reload configuration from all sources."""
        # Layer 1: Defaults
        merged = self._load_yaml(self._defaults_path)

        # Layer 2: User config file (if provided)
        if self._config_path and Path(self._config_path).exists():
            user_config = self._load_config_file(self._config_path)
            merged = _deep_merge(merged, user_config)

        # Layer 3: Environment variables
        if self._load_env:
            env_vars = self._collect_env_vars()
            merged = _walk_and_substitute(merged, env_vars)

        # Add app_name if not set
        merged.setdefault("app_name", "AI Studio Local")
        merged.setdefault("version", "0.1.0")

        # Store raw and validate
        self._raw_config = merged
        self._config = AppConfig.model_validate(merged)

    # ──────────────────────────────────────────
    # Convenience accessors
    # ──────────────────────────────────────────

    def get(self, key: str, default: Any = None) -> Any:
        """Get a config value by dot-separated key (e.g. 'hardware.device').

        Args:
            key: Dot-separated config key.
            default: Default value if key not found.

        Returns:
            Config value or default.
        """
        parts = key.split(".")
        current: Any = self._raw_config
        for part in parts:
            if isinstance(current, dict):
                current = current.get(part)
            else:
                return default
            if current is None:
                return default
        return current

    # ──────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────

    def _load_yaml(self, path: str) -> Dict[str, Any]:
        """Load a YAML file and return its contents as a dict.

        Args:
            path: Path to YAML file.

        Returns:
            Parsed YAML contents.

        Raises:
            FileNotFoundError: If the file does not exist.
            yaml.YAMLError: If the YAML is malformed.
        """
        filepath = Path(path)
        if not filepath.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        with open(filepath, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data if isinstance(data, dict) else {}

    def _load_json(self, path: str) -> Dict[str, Any]:
        """Load a JSON file and return its contents as a dict.

        Args:
            path: Path to JSON file.

        Returns:
            Parsed JSON contents.

        Raises:
            FileNotFoundError: If the file does not exist.
            json.JSONDecodeError: If the JSON is malformed.
        """
        filepath = Path(path)
        if not filepath.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}

    def _load_config_file(self, path: str) -> Dict[str, Any]:
        """Load a config file, auto-detecting format from extension.

        Args:
            path: Path to config file (.yaml, .yml, or .json).

        Returns:
            Parsed config contents.

        Raises:
            ValueError: If the file format is not supported.
        """
        ext = Path(path).suffix.lower()
        if ext in (".yaml", ".yml"):
            return self._load_yaml(path)
        elif ext == ".json":
            return self._load_json(path)
        raise ValueError(
            f"Unsupported config file format: '{ext}'. "
            f"Supported: .yaml, .yml, .json"
        )

    def _collect_env_vars(self) -> Dict[str, str]:
        """Collect environment variables from .env file and system.

        Returns:
            Dictionary of environment variables.
        """
        # Load .env file if it exists
        env_path = self._env_file
        if env_path is None:
            # Look for .env in CWD
            cwd_env = Path.cwd() / ".env"
            if cwd_env.exists():
                env_path = str(cwd_env)

        if env_path:
            load_dotenv(dotenv_path=env_path, override=False)

        # Return all env vars (system + .env)
        return dict(os.environ)