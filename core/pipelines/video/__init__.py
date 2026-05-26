"""
Video generation pipelines for AI Studio Local.

Provides:
- TextToVideoPipeline: generate video from text prompts
- ImageToVideoPipeline: generate video from image + prompt
- FrameInterpolationPipeline: interpolate frames for smoother video
"""

from core.pipelines.video.text_to_video import TextToVideoPipeline, TextToVideoParams
from core.pipelines.video.image_to_video import ImageToVideoPipeline, ImageToVideoParams
from core.pipelines.video.frame_interp import FrameInterpolationPipeline, FrameInterpolationParams

__all__ = [
    "TextToVideoPipeline",
    "TextToVideoParams",
    "ImageToVideoPipeline",
    "ImageToVideoParams",
    "FrameInterpolationPipeline",
    "FrameInterpolationParams",
]