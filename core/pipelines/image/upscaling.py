"""
Upscaling pipeline using Hugging Face Diffusers.

Upscales an input image by 2x or 4x using dedicated upscaling models.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Optional

import torch

from core.config import PipelineType
from core.models.loader import ModelLoader
from core.pipelines.base import BasePipeline, GenerationParams, GenerationResult

logger = logging.getLogger(__name__)


@dataclass
class UpscalingParams(GenerationParams):
    """Parameters specific to upscaling generation."""

    image: Any = None
    """Input PIL image to upscale."""

    scale_factor: int = 2
    """Upscaling factor (2 or 4)."""


class UpscalingPipeline(BasePipeline):
    """Pipeline for upscaling images by 2x or 4x."""

    UPSCALER_MODELS = {
        2: "stabilityai/sd-x2-latent-upscaler",
        4: "stabilityai/sd-x4-upscaler",
    }

    def __init__(self, model_loader: ModelLoader) -> None:
        """Initialize the pipeline."""
        self._model_loader = model_loader

    @property
    def pipeline_type(self) -> str:
        return PipelineType.UPSCALING.value

    def validate_params(self, params: GenerationParams) -> None:
        """Validate upscaling-specific parameters."""
        super().validate_params(params)
        if not isinstance(params, UpscalingParams):
            raise ValueError("UpscalingParams required for upscaling pipeline")
        if params.image is None:
            raise ValueError("An input image is required for upscaling")
        if params.scale_factor not in (2, 4):
            raise ValueError(
                f"Scale factor must be 2 or 4, got {params.scale_factor}"
            )

    def _run(self, params: GenerationParams) -> GenerationResult:
        """Execute upscaling."""
        up_params: UpscalingParams = params  # type: ignore[assignment]
        repo_id = self._get_upscaler_repo_id(up_params.scale_factor)

        pipeline = self._model_loader.load_model(repo_id)

        kwargs: dict[str, Any] = {"image": up_params.image}
        if params.prompt:
            kwargs["prompt"] = params.prompt

        logger.info(
            f"Upscaling image by {up_params.scale_factor}x using {repo_id}"
        )

        start_time = time.time()
        result = pipeline(**kwargs)
        elapsed = time.time() - start_time

        images = result.images if hasattr(result, "images") else []

        logger.info(f"Upscaled {len(images)} image(s) in {elapsed:.2f}s")

        return GenerationResult(
            images=images,
            elapsed_seconds=elapsed,
            metadata={
                "pipeline": self.pipeline_type,
                "prompt": params.prompt,
                "scale_factor": up_params.scale_factor,
                "upscaler_model": repo_id,
                "elapsed_seconds": round(elapsed, 2),
            },
        )

    def _get_upscaler_repo_id(self, scale_factor: int) -> str:
        """Get the HF repo ID for the upscaler."""
        repo_id = self.UPSCALER_MODELS.get(scale_factor)
        if repo_id is None:
            raise ValueError(f"No upscaler available for scale factor {scale_factor}")
        return repo_id