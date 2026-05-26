"""
Image-to-image pipeline using Hugging Face Diffusers.

Generates image variations from an input image + text prompt.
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
class Img2ImgParams(GenerationParams):
    """Parameters specific to img2img generation."""

    image: Any = None
    """Input PIL image to use as starting point."""

    strength: float = 0.75
    """How much to transform the image (0.0 = no change, 1.0 = full change)."""


class Img2ImgPipeline(BasePipeline):
    """Pipeline for generating images from an input image + text prompt."""

    def __init__(self, model_loader: ModelLoader) -> None:
        """Initialize the pipeline.

        Args:
            model_loader: ModelLoader instance for loading diffusion models.
        """
        self._model_loader = model_loader

    @property
    def pipeline_type(self) -> str:
        return PipelineType.IMG2IMG.value

    def validate_params(self, params: GenerationParams) -> None:
        """Validate img2img-specific parameters."""
        super().validate_params(params)
        if not isinstance(params, Img2ImgParams) or params.image is None:
            raise ValueError("An input image is required for img2img pipeline")

    def _run(self, params: GenerationParams) -> GenerationResult:
        """Execute img2img generation.

        Args:
            params: Validated generation parameters (must be Img2ImgParams).

        Returns:
            GenerationResult with generated images and metadata.
        """
        img2img_params: Img2ImgParams = params  # type: ignore[assignment]
        pipeline = self._model_loader.load_model(self._get_model_id())

        # Set up generator for reproducibility
        generator = None
        if params.seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(params.seed)

        # Build kwargs
        kwargs: dict[str, Any] = {
            "prompt": params.prompt,
            "image": img2img_params.image,
            "strength": img2img_params.strength,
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

        # Run inference
        logger.info(
            f"Generating {params.batch_size} image(s) via img2img with prompt: "
            f"'{params.prompt[:60]}{'...' if len(params.prompt) > 60 else ''}'"
        )
        start_time = time.time()
        result = pipeline(**kwargs)
        elapsed = time.time() - start_time

        images = result.images if hasattr(result, "images") else []

        logger.info(f"Generated {len(images)} image(s) in {elapsed:.2f}s")

        return GenerationResult(
            images=images,
            elapsed_seconds=elapsed,
            metadata={
                "pipeline": self.pipeline_type,
                "prompt": params.prompt,
                "negative_prompt": params.negative_prompt,
                "width": params.width,
                "height": params.height,
                "strength": img2img_params.strength,
                "steps": params.num_inference_steps,
                "guidance_scale": params.guidance_scale,
                "seed": params.seed,
                "batch_size": params.batch_size,
                "elapsed_seconds": round(elapsed, 2),
            },
        )

    def _get_model_id(self) -> str:
        """Get the model ID to use for img2img generation."""
        from core.models.registry import ModelRegistry

        registry = ModelRegistry()
        model_id = registry.get_default_model(PipelineType.IMG2IMG)
        if model_id is None:
            available = registry.list_models(PipelineType.IMG2IMG)
            if available:
                model_id = available[0].id
            else:
                raise ValueError("No img2img model found in registry")
        return model_id