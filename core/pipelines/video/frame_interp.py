"""
Frame interpolation pipeline for AI Studio Local.

Doubles the frame rate of generated videos by interpolating
between consecutive frames using FILM or similar models.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from core.pipelines.base import BasePipeline, GenerationParams, GenerationResult

logger = logging.getLogger(__name__)


@dataclass
class FrameInterpolationParams(GenerationParams):
    """Parameters for frame interpolation.

    Extends GenerationParams with:
    - frames: list of input frames (PIL Images) to interpolate
    - factor: interpolation factor (2 = double frame count)
    - batch_size: frames processed per batch
    """

    frames: List[Any] = field(default_factory=list)
    factor: int = 2
    batch_size: int = 4

    def validate(self) -> None:
        """Validate frame interpolation parameters."""
        # Skip base prompt validation for interpolation
        if self.factor < 2 or self.factor > 8:
            raise ValueError(
                f"factor must be between 2 and 8, got {self.factor}"
            )
        if not self.frames:
            raise ValueError("Input frames list cannot be empty")
        if self.batch_size < 1 or self.batch_size > 32:
            raise ValueError(
                f"batch_size must be between 1 and 32, got {self.batch_size}"
            )


class FrameInterpolationPipeline(BasePipeline):
    """Pipeline for frame interpolation.

    Uses FILM (Frame Interpolation for Large Motion) or similar
    models to create smooth transitions between frames.
    """

    @property
    def pipeline_type(self) -> str:
        return "frame-interpolation"

    def __init__(self, model_loader: Any) -> None:
        """Initialize the frame interpolation pipeline.

        Args:
            model_loader: ModelLoader instance for loading models.
        """
        self._model_loader = model_loader
        self._pipeline = None

    def _load_pipeline(self) -> Any:
        """Lazy-load the underlying interpolation model.

        Returns:
            The loaded pipeline object.

        Raises:
            ImportError: If torch/diffusers are not installed.
        """
        if self._pipeline is not None:
            return self._pipeline

        try:
            from diffusers import FilmInterpolatorPipeline
            import torch

            repo_id = "google/filmed"  # Default FILM model
            self._pipeline = FilmInterpolatorPipeline.from_pretrained(
                repo_id,
                torch_dtype=torch.float16,
            )
            self._pipeline.to("cuda" if torch.cuda.is_available() else "cpu")
            logger.info(f"Loaded frame interpolation model: {repo_id}")
            return self._pipeline

        except ImportError as e:
            # If FILM is not available, fall back to simple linear interpolation
            logger.warning(
                "FILM model not available, using simple frame duplication. "
                "Install film-interpolation or use a compatible model."
            )
            return None

    def _run(self, params: FrameInterpolationParams) -> GenerationResult:
        """Interpolate frames to increase frame rate.

        Args:
            params: Validated frame interpolation parameters.

        Returns:
            GenerationResult with interpolated frames.
        """
        import time

        pipeline = self._load_pipeline()
        start = time.time()

        input_frames = params.frames
        factor = params.factor

        if pipeline is not None:
            # Use ML-based interpolation
            interpolated = self._ml_interpolate(pipeline, input_frames, factor)
        else:
            # Fallback: linear frame doubling
            interpolated = self._linear_interpolate(input_frames, factor)

        elapsed = time.time() - start

        metadata = {
            "pipeline": "frame-interpolation",
            "input_frames": len(input_frames),
            "output_frames": len(interpolated),
            "factor": factor,
            "elapsed_seconds": round(elapsed, 2),
        }

        return GenerationResult(
            images=interpolated,
            videos=[],
            metadata=metadata,
            elapsed_seconds=elapsed,
        )

    def _ml_interpolate(
        self, pipeline: Any, frames: List[Any], factor: int
    ) -> List[Any]:
        """Interpolate frames using an ML model.

        Args:
            pipeline: The loaded interpolation model.
            frames: Input frames.
            factor: Interpolation factor.

        Returns:
            List of interpolated frames.
        """
        import torch

        result_frames: List[Any] = []
        num_passes = factor.bit_length() - 1  # log2(factor)

        for i in range(len(frames) - 1):
            frame_a = frames[i]
            frame_b = frames[i + 1]
            result_frames.append(frame_a)

            current_a = frame_a
            current_b = frame_b
            for _ in range(num_passes):
                interpolated = pipeline(
                    frame_a=current_a,
                    frame_b=current_b,
                )
                if hasattr(interpolated, "frames"):
                    mid_frame = interpolated.frames[0]
                else:
                    mid_frame = interpolated
                result_frames.append(mid_frame)
                current_a = mid_frame

        result_frames.append(frames[-1])
        return result_frames

    @staticmethod
    def _linear_interpolate(frames: List[Any], factor: int) -> List[Any]:
        """Simple linear interpolation by frame duplication.

        Args:
            frames: Input frames.
            factor: Interpolation factor.

        Returns:
            List of interpolated frames.
        """
        result: List[Any] = []
        for i in range(len(frames) - 1):
            result.append(frames[i])
            for j in range(1, factor):
                # Linear blend between frame[i] and frame[i+1]
                alpha = j / factor
                blended = FrameInterpolationPipeline._blend_frames(
                    frames[i], frames[i + 1], alpha
                )
                result.append(blended)
        result.append(frames[-1])
        return result

    @staticmethod
    def _blend_frames(frame_a: Any, frame_b: Any, alpha: float) -> Any:
        """Blend two frames together with a given alpha.

        Args:
            frame_a: First frame.
            frame_b: Second frame.
            alpha: Blend factor (0.0 = all frame_a, 1.0 = all frame_b).

        Returns:
            Blended PIL Image.
        """
        from PIL import Image

        if not isinstance(frame_a, Image.Image):
            frame_a = Image.fromarray(frame_a)
        if not isinstance(frame_b, Image.Image):
            frame_b = Image.fromarray(frame_b)

        return Image.blend(frame_a, frame_b, alpha)