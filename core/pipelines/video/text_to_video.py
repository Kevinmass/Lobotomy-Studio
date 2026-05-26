"""
Text-to-Video pipeline for AI Studio Local.

Generates video from text prompts using diffusion models
like ModelScope T2V or CogVideo.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from core.pipelines.base import BasePipeline, GenerationParams, GenerationResult

logger = logging.getLogger(__name__)


@dataclass
class TextToVideoParams(GenerationParams):
    """Parameters for text-to-video generation.

    Extends GenerationParams with video-specific fields:
    - num_frames: number of frames to generate
    - fps: frames per second for the output video
    """

    num_frames: int = 16
    fps: int = 8
    decode_chunk_size: int = 8  # frames decoded at once (memory optimization)

    def validate(self) -> None:
        """Validate text-to-video parameters."""
        super().validate()
        if self.num_frames < 1 or self.num_frames > 128:
            raise ValueError(
                f"num_frames must be between 1 and 128, got {self.num_frames}"
            )
        if self.fps < 1 or self.fps > 60:
            raise ValueError(f"fps must be between 1 and 60, got {self.fps}")
        if self.decode_chunk_size < 1 or self.decode_chunk_size > 64:
            raise ValueError(
                f"decode_chunk_size must be between 1 and 64, got {self.decode_chunk_size}"
            )


class TextToVideoPipeline(BasePipeline):
    """Pipeline for generating video from text prompts.

    Uses Hugging Face Diffusers TextToVideoSDPipeline or equivalent models.
    Falls back gracefully if dependencies are not installed.
    """

    @property
    def pipeline_type(self) -> str:
        return "text-to-video"

    def __init__(self, model_loader: Any) -> None:
        """Initialize the text-to-video pipeline.

        Args:
            model_loader: ModelLoader instance for loading models.
        """
        self._model_loader = model_loader
        self._pipeline = None

    def _load_pipeline(self) -> Any:
        """Lazy-load the underlying diffusers pipeline.

        Returns:
            The loaded pipeline object.

        Raises:
            ImportError: If torch/diffusers are not installed.
        """
        if self._pipeline is not None:
            return self._pipeline

        try:
            from diffusers import DiffusionPipeline
            import torch

            repo_id = self._model_loader.resolve_repo_id("text-to-video")
            self._pipeline = DiffusionPipeline.from_pretrained(
                repo_id,
                torch_dtype=torch.float16,
                variant="fp16",
            )
            self._pipeline.to("cuda" if torch.cuda.is_available() else "cpu")
            self._pipeline.enable_model_cpu_offload()
            logger.info(f"Loaded text-to-video model: {repo_id}")
            return self._pipeline

        except ImportError as e:
            raise ImportError(
                "PyTorch/Diffusers not installed. Cannot run video generation.\n"
                "Install GPU dependencies with: pip install -r requirements/gpu.txt"
            ) from e

    def _run(self, params: TextToVideoParams) -> GenerationResult:
        """Generate a video from a text prompt.

        Args:
            params: Validated text-to-video parameters.

        Returns:
            GenerationResult containing the generated video frames and metadata.
        """
        import time
        import torch

        pipeline = self._load_pipeline()
        start = time.time()

        # Set up generator for reproducibility
        generator = None
        if params.seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(params.seed)

        # Generate frames
        result = pipeline(
            prompt=params.prompt,
            negative_prompt=params.negative_prompt,
            num_frames=params.num_frames,
            num_inference_steps=params.num_inference_steps,
            guidance_scale=params.guidance_scale,
            width=params.width,
            height=params.height,
            generator=generator,
            decode_chunk_size=params.decode_chunk_size,
        )

        elapsed = time.time() - start
        frames = result.frames[0] if hasattr(result, "frames") and result.frames else []

        # Build metadata
        metadata = {
            "pipeline": "text-to-video",
            "prompt": params.prompt,
            "negative_prompt": params.negative_prompt,
            "num_frames": params.num_frames,
            "fps": params.fps,
            "width": params.width,
            "height": params.height,
            "num_inference_steps": params.num_inference_steps,
            "guidance_scale": params.guidance_scale,
            "seed": params.seed,
            "elapsed_seconds": round(elapsed, 2),
        }

        return GenerationResult(
            images=frames,
            videos=[],  # raw frames stored in images; video assembly is done by OutputManager
            metadata=metadata,
            elapsed_seconds=elapsed,
        )