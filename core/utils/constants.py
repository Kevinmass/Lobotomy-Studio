"""
System-wide constants for AI Studio Local.

Centralizes default paths, env var names, model aliases,
version strings, and other magic values used across the project.
"""

from __future__ import annotations

from pathlib import Path

# ──────────────────────────────────────────────
# Version
# ──────────────────────────────────────────────

VERSION = "0.1.0"
APP_NAME = "AI Studio Local"

# ──────────────────────────────────────────────
# Environment variable names
# ──────────────────────────────────────────────

ENV_HF_TOKEN = "HF_TOKEN"
ENV_DEFAULT_MODEL = "AI_STUDIO_DEFAULT_MODEL"
ENV_DEFAULT_DEVICE = "AI_STUDIO_DEFAULT_DEVICE"
ENV_DEFAULT_DTYPE = "AI_STUDIO_DEFAULT_DTYPE"
ENV_OUTPUT_DIR = "AI_STUDIO_OUTPUT_DIR"
ENV_LOG_LEVEL = "AI_STUDIO_LOG_LEVEL"
ENV_CACHE_DIR = "AI_STUDIO_CACHE_DIR"

ALL_ENV_VARS = frozenset({
    ENV_HF_TOKEN,
    ENV_DEFAULT_MODEL,
    ENV_DEFAULT_DEVICE,
    ENV_DEFAULT_DTYPE,
    ENV_OUTPUT_DIR,
    ENV_LOG_LEVEL,
    ENV_CACHE_DIR,
})

# ──────────────────────────────────────────────
# Default paths (relative to project root)
# ──────────────────────────────────────────────

DEFAULT_OUTPUT_DIR = "outputs"
DEFAULT_IMAGES_DIR = "images"
DEFAULT_VIDEOS_DIR = "videos"
DEFAULT_PREVIEWS_DIR = "previews"
DEFAULT_DB_PATH = "data/ai_studio.db"
DEFAULT_CONFIG_FILE = "config.yaml"
DEFAULT_LOCAL_CONFIG_FILE = "config.local.yaml"

# ──────────────────────────────────────────────
# HF cache
# ──────────────────────────────────────────────

HF_CACHE_DIR = str(Path.home() / ".cache" / "huggingface")
HF_HUB_ENV = "HF_HUB_CACHE"

# ──────────────────────────────────────────────
# Model defaults
# ──────────────────────────────────────────────

DEFAULT_MODEL_ID = "stabilityai/sd-turbo"
DEFAULT_MODEL_ALIAS = "sd-turbo"

# Common model repo IDs
MODEL_REPOS = {
    "sd-turbo": "stabilityai/sd-turbo",
    "sdxl-turbo": "stabilityai/sdxl-turbo",
    "sd-1.5": "runwayml/stable-diffusion-v1-5",
    "sd-2.1": "stabilityai/stable-diffusion-2-1",
    "sd-xl": "stabilityai/stable-diffusion-xl-base-1.0",
    "sd-inpainting": "runwayml/stable-diffusion-inpainting",
    "sd-image-variations": "lambdalabs/sd-image-variations-diffusers",
    "sdxl-inpainting": "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
    "svd": "stabilityai/stable-video-diffusion-img2vid",
    "svd-xt": "stabilityai/stable-video-diffusion-img2vid-xt",
}

# ──────────────────────────────────────────────
# Hardware / device constants
# ──────────────────────────────────────────────

CUDA_MINIMUM_VRAM_GB = 2.0  # Minimum VRAM in GB for CUDA to be beneficial
CUDA_RECOMMENDED_VRAM_GB = 8.0  # Recommended VRAM for SD models
SDXL_MINIMUM_VRAM_GB = 6.0  # Minimum VRAM for SDXL
VIDEO_MINIMUM_VRAM_GB = 8.0  # Minimum VRAM for video models

# ──────────────────────────────────────────────
# Image / video limits
# ──────────────────────────────────────────────

MIN_IMAGE_SIZE = 64
MAX_IMAGE_SIZE = 4096
DEFAULT_IMAGE_SIZE = 512
MULTIPLE_OF = 8  # Dimensions must be multiples of this

MIN_STEPS = 1
MAX_STEPS = 150
DEFAULT_STEPS = 30

MIN_CFG_SCALE = 1.0
MAX_CFG_SCALE = 20.0
DEFAULT_CFG_SCALE = 7.0

MIN_FRAMES = 1
MAX_FRAMES = 256
DEFAULT_FRAMES = 16

MIN_FPS = 1
MAX_FPS = 60
DEFAULT_FPS = 8

# ──────────────────────────────────────────────
# File extensions
# ──────────────────────────────────────────────

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".webm", ".gif"})
CONFIG_EXTENSIONS = frozenset({".yaml", ".yml", ".json"})
LORA_EXTENSIONS = frozenset({".safetensors", ".bin", ".pt"})
EMBEDDING_EXTENSIONS = frozenset({".pt", ".bin", ".safetensors"})
METADATA_EXTENSION = ".json"

# Supported output formats
SUPPORTED_IMAGE_FORMATS = frozenset({"png", "jpg", "jpeg", "webp"})
SUPPORTED_VIDEO_FORMATS = frozenset({"mp4", "webm", "gif"})

# ──────────────────────────────────────────────
# Scheduler constants
# ──────────────────────────────────────────────

DEFAULT_QUEUE_CAPACITY = 100
DEFAULT_MAX_CONCURRENT = 1
DEFAULT_POLL_INTERVAL = 1.0
DEFAULT_PRIORITY = 5
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_DELAY = 5.0