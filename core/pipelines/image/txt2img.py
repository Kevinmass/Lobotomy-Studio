"""
Text-to-image pipeline using Hugging Face Diffusers.

Generates images from text prompts using diffusion models.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

import torch

from core.config import PipelineType
from core.models.loader import ModelLoader
from core.pipelines.base import BasePipeline, GenerationParams, GenerationResult

logger = logging.getLogger(__name__)


class Txt2ImgParams(GenerationParams):
    """Parameters specific to txt2img generation."""

    pass  # Uses all base parameters directly


class Txt2ImgPipeline(BasePipeline):
    """Pipeline for generating images from text prompts."""

    def __init__(self, model_loader: ModelLoader) -> None:
        """Initialize the pipeline.

        Args:
            model_loader: ModelLoader instance for loading diffusion models.
        """
        self._model_loader = model_loader

    @property
    def pipeline_type(self) -> str:
        return PipelineType.TXT2IMG.value

    def _run(self, params: GenerationParams) -> GenerationResult:
        """Execute txt2img generation.

        Args:
            params: Validated generation parameters.

        Returns:
            GenerationResult with generated images and metadata.
        """
        # Load the model (uses default txt2img model from registry)
        pipeline = self._model_loader.load_model(self._get_model_id())

        # Set up generator for reproducibility
        generator = None
        if params.seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(params.seed)

        # Build kwargs
        kwargs: dict[str, Any] = {
            "prompt": params.prompt,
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
            f"Generating {params.batch_size} image(s) with prompt: "
            f"'{params.prompt[:60]}{'...' if len(params.prompt) > 60 else ''}'"
        )
        start_time = time.time()
        result = pipeline(**kwargs)
        elapsed = time.time() - start_time

        images = result.images if hasattr(result, "images") else []

        logger.info(
            f"Generated {len(images)} image(s) in {elapsed:.2f}s"
        )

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
        """Get the model ID to use for generation.

        Uses the default txt2img model from the registry.
        """
        from core.models.registry import ModelRegistry

        registry = ModelRegistry()
        model_id = registry.get_default_model(PipelineType.TXT2IMG)
        if model_id is None:
            available = registry.list_models(PipelineType.TXT2IMG)
            if available:
                model_id = available[0].id
            else:
                raise ValueError("No txt2img model found in registry")
        return model_id