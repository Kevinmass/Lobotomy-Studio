"""
Image-to-Video pipeline for AI Studio Local.

Generates video from an input image + prompt using models
like Stable Video Diffusion (SVD) or I2VGen-XL.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from core.pipelines.base import BasePipeline, GenerationParams, GenerationResult

logger = logging.getLogger(__name__)


@dataclass
class ImageToVideoParams(GenerationParams):
    """Parameters for image-to-video generation.

    Extends GenerationParams with:
    - image: input image (PIL Image or numpy array)
    - num_frames: number of frames to generate
    - fps: frames per second
    - decode_chunk_size: frames decoded at once (memory optimization)
    - noise_strength: amount of variation from the input image (0.0-1.0)
    """

    image: Any = None
    num_frames: int = 16
    fps: int = 8
    decode_chunk_size: int = 8
    noise_strength: float = 0.65

    def validate(self) -> None:
        """Validate image-to-video parameters."""
        super().validate()
        if self.num_frames < 1 or self.num_frames > 128:
            raise ValueError(
                f"num_frames must be between 1 and 128, got {self.num_frames}"
            )
        if self.fps < 1 or self.fps > 60:
            raise ValueError(f"fps must be between 1 and 60, got {self.fps}")
        if self.noise_strength < 0.0 or self.noise_strength > 1.0:
            raise ValueError(
                f"noise_strength must be between 0.0 and 1.0, got {self.noise_strength}"
            )
        if self.decode_chunk_size < 1 or self.decode_chunk_size > 64:
            raise ValueError(
                f"decode_chunk_size must be between 1 and 64, got {self.decode_chunk_size}"
            )


class ImageToVideoPipeline(BasePipeline):
    """Pipeline for generating video from an image + text prompt.

    Uses Stable Video Diffusion or similar image-to-video models.
    """

    @property
    def pipeline_type(self) -> str:
        return "image-to-video"

    def __init__(self, model_loader: Any) -> None:
        """Initialize the image-to-video pipeline.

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
            from diffusers import StableVideoDiffusionPipeline
            import torch

            repo_id = self._model_loader.resolve_repo_id("image-to-video")
            self._pipeline = StableVideoDiffusionPipeline.from_pretrained(
                repo_id,
                torch_dtype=torch.float16,
                variant="fp16",
            )
            self._pipeline.to("cuda" if torch.cuda.is_available() else "cpu")
            self._pipeline.enable_model_cpu_offload()
            logger.info(f"Loaded image-to-video model: {repo_id}")
            return self._pipeline

        except ImportError as e:
            raise ImportError(
                "PyTorch/Diffusers not installed. Cannot run video generation.\n"
                "Install GPU dependencies with: pip install -r requirements/gpu.txt"
            ) from e

    def _run(self, params: ImageToVideoParams) -> GenerationResult:
        """Generate a video from an input image and prompt.

        Args:
            params: Validated image-to-video parameters.

        Returns:
            GenerationResult containing the generated video frames and metadata.
        """
        import time
        import torch

        pipeline = self._load_pipeline()
        start = time.time()

        # Prepare input image
        image = params.image
        if image is None:
            raise ValueError("Input image is required for image-to-video generation")

        # Ensure image is in RGB mode
        from PIL import Image
        if isinstance(image, Image.Image):
            if image.mode != "RGB":
                image = image.convert("RGB")

        # Set up generator for reproducibility
        generator = None
        if params.seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(params.seed)

        # Generate video frames
        result = pipeline(
            image=image,
            prompt=params.prompt or None,
            negative_prompt=params.negative_prompt,
            num_frames=params.num_frames,
            num_inference_steps=params.num_inference_steps,
            guidance_scale=params.guidance_scale,
            width=params.width,
            height=params.height,
            generator=generator,
            decode_chunk_size=params.decode_chunk_size,
            noise_strength=params.noise_strength,
        )

        elapsed = time.time() - start
        frames = result.frames[0] if hasattr(result, "frames") and result.frames else []

        # Build metadata
        metadata = {
            "pipeline": "image-to-video",
            "prompt": params.prompt,
            "negative_prompt": params.negative_prompt,
            "num_frames": params.num_frames,
            "fps": params.fps,
            "width": params.width,
            "height": params.height,
            "num_inference_steps": params.num_inference_steps,
            "guidance_scale": params.guidance_scale,
            "seed": params.seed,
            "noise_strength": params.noise_strength,
            "elapsed_seconds": round(elapsed, 2),
        }

        return GenerationResult(
            images=frames,
            videos=[],
            metadata=metadata,
            elapsed_seconds=elapsed,
        )