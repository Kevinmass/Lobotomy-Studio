"""
Configuration loading, validation, and management.

Provides:
- ConfigLoader: loads YAML/JSON config with defaults + env var substitution
- AppConfig: Pydantic-validated configuration schema
- get_default_config(): singleton access to default config
- reset_default_config(): reset singleton (for testing)
"""

from core.config.loader import ConfigLoader, get_default_config, reset_default_config
from core.config.schema import (
    AppConfig,
    DeviceType,
    DType,
    HardwareConfig,
    ImagePipelineConfig,
    LogLevel,
    LoggingConfig,
    LoRAConfig,
    ModelConfig,
    PipelineType,
    SchedulerConfig,
    StorageConfig,
    VideoPipelineConfig,
)

__all__ = [
    # Loader
    "ConfigLoader",
    "get_default_config",
    "reset_default_config",
    # Schema
    "AppConfig",
    "DeviceType",
    "DType",
    "HardwareConfig",
    "ImagePipelineConfig",
    "LogLevel",
    "LoggingConfig",
    "LoRAConfig",
    "ModelConfig",
    "PipelineType",
    "SchedulerConfig",
    "StorageConfig",
    "VideoPipelineConfig",
]