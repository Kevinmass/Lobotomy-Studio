"""
Configuration schema definitions using Pydantic.

Provides validated data models for:
- Hardware configuration (device, dtype, offloading)
- Model registry entries
- Pipeline parameters
- Scheduler settings
- Storage and output paths
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


# ──────────────────────────────────────────────
# Enums
# ──────────────────────────────────────────────


class DeviceType(str, Enum):
    """Supported compute devices."""

    AUTO = "auto"
    CPU = "cpu"
    CUDA = "cuda"
    MPS = "mps"


class DType(str, Enum):
    """Supported tensor dtypes."""

    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"
    INT8 = "int8"


class PipelineType(str, Enum):
    """Supported pipeline types."""

    TXT2IMG = "txt2img"
    IMG2IMG = "img2img"
    INPAINTING = "inpainting"
    UPSCALING = "upscaling"
    TEXT_TO_VIDEO = "text-to-video"
    IMAGE_TO_VIDEO = "image-to-video"


class LogLevel(str, Enum):
    """Logging levels."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


# ──────────────────────────────────────────────
# Hardware config
# ──────────────────────────────────────────────


class HardwareConfig(BaseModel):
    """Hardware-related configuration."""

    device: DeviceType = Field(
        default=DeviceType.AUTO,
        description="Compute device to use (auto-detect if 'auto')",
    )
    dtype: DType = Field(
        default=DType.FP16,
        description="Default tensor dtype for inference",
    )
    enable_cpu_offload: bool = Field(
        default=False,
        description="Enable sequential CPU offloading to reduce VRAM usage",
    )
    enable_attention_slicing: bool = Field(
        default=False,
        description="Enable attention slicing for lower VRAM usage",
    )
    vram_usage_threshold: float = Field(
        default=0.9,
        ge=0.0,
        le=1.0,
        description="Fraction of VRAM usage threshold before applying optimizations",
    )

    @field_validator("device", mode="before")
    @classmethod
    def validate_device(cls, v: str) -> str:
        """Normalize device string."""
        return v.lower().strip()


# ──────────────────────────────────────────────
# Model configuration
# ──────────────────────────────────────────────


class LoRAConfig(BaseModel):
    """LoRA adapter configuration."""

    path: str = Field(..., description="Path or HF repo ID for the LoRA weights")
    weight: float = Field(
        default=1.0,
        ge=0.0,
        le=2.0,
        description="LoRA merge weight / scale",
    )
    target_modules: Optional[List[str]] = Field(
        default=None,
        description="Specific modules to apply LoRA to (None = all supported)",
    )


class ModelConfig(BaseModel):
    """Configuration for a single model entry."""

    id: str = Field(..., description="Unique identifier for this model")
    repo_id: str = Field(..., description="Hugging Face model repo ID")
    pipeline_type: PipelineType = Field(
        default=PipelineType.TXT2IMG,
        description="Type of pipeline this model supports",
    )
    variant: Optional[str] = Field(
        default=None,
        description="Model variant (e.g. 'fp16')",
    )
    default: bool = Field(
        default=False,
        description="Whether this is the default model for its pipeline type",
    )
    loras: List[LoRAConfig] = Field(
        default_factory=list,
        description="LoRA adapters to load with this model",
    )
    embedding_paths: List[str] = Field(
        default_factory=list,
        description="Paths to textual inversion embeddings",
    )
    allow_quantization: bool = Field(
        default=True,
        description="Allow int8 quantization for this model",
    )
    max_batch_size: int = Field(
        default=1,
        ge=1,
        le=64,
        description="Maximum batch size for this model",
    )


# ──────────────────────────────────────────────
# Pipeline configuration
# ──────────────────────────────────────────────


class ImagePipelineConfig(BaseModel):
    """Default parameters for image generation pipelines."""

    default_steps: int = Field(
        default=30,
        ge=1,
        le=150,
        description="Default number of inference steps",
    )
    default_cfg_scale: float = Field(
        default=7.0,
        ge=1.0,
        le=20.0,
        description="Default classifier-free guidance scale",
    )
    default_width: int = Field(
        default=512,
        ge=64,
        le=2048,
        multiple_of=8,
        description="Default output width",
    )
    default_height: int = Field(
        default=512,
        ge=64,
        le=2048,
        multiple_of=8,
        description="Default output height",
    )
    max_width: int = Field(default=2048, ge=64, le=4096, description="Maximum width")
    max_height: int = Field(default=2048, ge=64, le=4096, description="Maximum height")
    enable_safety_checker: bool = Field(
        default=False,
        description="Enable NSFW safety checker (disabled by default for local use)",
    )


class VideoPipelineConfig(BaseModel):
    """Default parameters for video generation pipelines."""

    default_num_frames: int = Field(
        default=16,
        ge=1,
        le=128,
        description="Default number of frames to generate",
    )
    default_fps: int = Field(default=8, ge=1, le=60, description="Default FPS")
    max_frames: int = Field(
        default=64,
        ge=1,
        le=256,
        description="Maximum number of frames",
    )
    enable_frame_interpolation: bool = Field(
        default=True,
        description="Enable frame interpolation for smoother video",
    )


# ──────────────────────────────────────────────
# Scheduler configuration
# ──────────────────────────────────────────────


class SchedulerConfig(BaseModel):
    """Job scheduler configuration."""

    max_concurrent_jobs: int = Field(
        default=1,
        ge=1,
        le=16,
        description="Maximum number of jobs running simultaneously",
    )
    queue_capacity: int = Field(
        default=100,
        ge=1,
        le=10000,
        description="Maximum queue size",
    )
    poll_interval_seconds: float = Field(
        default=1.0,
        ge=0.1,
        le=60.0,
        description="How often the worker polls for new jobs (seconds)",
    )
    default_priority: int = Field(
        default=5,
        ge=0,
        le=10,
        description="Default job priority (0=highest, 10=lowest)",
    )
    enable_retry: bool = Field(
        default=True,
        description="Enable automatic retry on failure",
    )
    max_retries: int = Field(
        default=3,
        ge=0,
        le=10,
        description="Maximum number of retry attempts",
    )
    retry_delay_seconds: float = Field(
        default=5.0,
        ge=0.0,
        le=300.0,
        description="Base delay between retries (exponential backoff)",
    )


# ──────────────────────────────────────────────
# Storage configuration
# ──────────────────────────────────────────────


class StorageConfig(BaseModel):
    """Storage and output configuration."""

    output_dir: str = Field(
        default="./outputs",
        description="Root directory for all outputs",
    )
    images_subdir: str = Field(
        default="images",
        description="Subdirectory for generated images",
    )
    videos_subdir: str = Field(
        default="videos",
        description="Subdirectory for generated videos",
    )
    previews_subdir: str = Field(
        default="previews",
        description="Subdirectory for previews / thumbnails",
    )
    save_metadata_sidecar: bool = Field(
        default=True,
        description="Save a JSON sidecar file with generation metadata",
    )
    db_path: str = Field(
        default="./data/ai_studio.db",
        description="Path to SQLite database file",
    )

    @property
    def images_dir(self) -> str:
        return str(Path(self.output_dir) / self.images_subdir)

    @property
    def videos_dir(self) -> str:
        return str(Path(self.output_dir) / self.videos_subdir)

    @property
    def previews_dir(self) -> str:
        return str(Path(self.output_dir) / self.previews_subdir)


# ──────────────────────────────────────────────
# Logging configuration
# ──────────────────────────────────────────────


class LoggingConfig(BaseModel):
    """Logging configuration."""

    level: LogLevel = Field(default=LogLevel.INFO, description="Logging level")
    file: Optional[str] = Field(default=None, description="Log file path (None = stdout)")
    format: str = Field(
        default="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        description="Log format string",
    )


# ──────────────────────────────────────────────
# Root configuration
# ──────────────────────────────────────────────


class AppConfig(BaseModel):
    """Root application configuration."""

    version: str = Field(default="0.1.0", description="Configuration schema version")
    app_name: str = Field(default="AI Studio Local", description="Application name")

    hardware: HardwareConfig = Field(
        default_factory=HardwareConfig,
        description="Hardware / device settings",
    )
    models: List[ModelConfig] = Field(
        default_factory=list,
        description="Registered models",
    )
    image_pipeline: ImagePipelineConfig = Field(
        default_factory=ImagePipelineConfig,
        description="Image pipeline defaults",
    )
    video_pipeline: VideoPipelineConfig = Field(
        default_factory=VideoPipelineConfig,
        description="Video pipeline defaults",
    )
    scheduler: SchedulerConfig = Field(
        default_factory=SchedulerConfig,
        description="Job scheduler settings",
    )
    storage: StorageConfig = Field(
        default_factory=StorageConfig,
        description="Storage and output paths",
    )
    logging: LoggingConfig = Field(
        default_factory=LoggingConfig,
        description="Logging configuration",
    )
    extra: Dict[str, Any] = Field(
        default_factory=dict,
        description="Extra / plugin-specific configuration",
    )

    @field_validator("app_name")
    @classmethod
    def validate_app_name(cls, v: str) -> str:
        """Ensure app name is not empty."""
        if not v.strip():
            raise ValueError("app_name must not be empty")
        return v.strip()