"""
Inpainting pipeline using Hugging Face Diffusers.

Fills masked areas of an image based on a text prompt.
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
class InpaintingParams(GenerationParams):
    """Parameters specific to inpainting generation."""

    image: Any = None
    """Input PIL image to inpaint."""

    mask_image: Any = None
    """PIL mask image (white = areas to inpaint, black = keep)."""


class InpaintingPipeline(BasePipeline):
    """Pipeline for inpainting -- filling masked areas of an image."""

    def __init__(self, model_loader: ModelLoader) -> None:
        """Initialize the pipeline."""
        self._model_loader = model_loader

    @property
    def pipeline_type(self) -> str:
        return PipelineType.INPAINTING.value

    def validate_params(self, params: GenerationParams) -> None:
        """Validate inpainting-specific parameters."""
        super().validate_params(params)
        if not isinstance(params, InpaintingParams):
            raise ValueError("InpaintingParams required for inpainting pipeline")
        if params.image is None:
            raise ValueError("An input image is required for inpainting")
        if params.mask_image is None:
            raise ValueError("A mask image is required for inpainting")

    def _run(self, params: GenerationParams) -> GenerationResult:
        """Execute inpainting generation."""
        inp_params: InpaintingParams = params  # type: ignore[assignment]
        pipeline = self._model_loader.load_model(self._get_model_id())

        generator = None
        if params.seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(params.seed)

        kwargs: dict[str, Any] = {
            "prompt": params.prompt,
            "image": inp_params.image,
            "mask_image": inp_params.mask_image,
            "width": params.width,
            "height": params.height,
            "num_inference_steps": params.num_inference_steps,
            "guidance_scale": params.guidance_scale,
            "num_images_per_prompt": params.batch_size,
        }
        if params.negative_prompt:
            kwargs["negative_prompt"] = params.negative_prompt
        if generator is not None:
            kwargs["generator"] = generator

        logger.info(
            f"Inpainting {params.batch_size} image(s) with prompt: "
            f"'{params.prompt[:60]}{'...' if len(params.prompt) > 60 else ''}'"
        )
        start_time = time.time()
        result = pipeline(**kwargs)
        elapsed = time.time() - start_time

        images = result.images if hasattr(result, "images") else []

        logger.info(f"Inpainted {len(images)} image(s) in {elapsed:.2f}s")

        return GenerationResult(
            images=images,
            elapsed_seconds=elapsed,
            metadata={
                "pipeline": self.pipeline_type,
                "prompt": params.prompt,
                "negative_prompt": params.negative_prompt,
                "width": params.width,
                "height": params.height,
                "steps": params.num_inference_steps,
                "guidance_scale": params.guidance_scale,
                "seed": params.seed,
                "batch_size": params.batch_size,
                "elapsed_seconds": round(elapsed, 2),
            },
        )

    def _get_model_id(self) -> str:
        """Get the model ID to use for inpainting."""
        from core.models.registry import ModelRegistry

        registry = ModelRegistry()
        model_id = registry.get_default_model(PipelineType.INPAINTING)
        if model_id is None:
            available = registry.list_models(PipelineType.INPAINTING)
            if available:
                model_id = available[0].id
            else:
                raise ValueError("No inpainting model found in registry")
        return model_id