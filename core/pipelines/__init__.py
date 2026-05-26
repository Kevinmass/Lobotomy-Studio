"""
Pipeline definitions for image and video generation.

Provides:
- BasePipeline: abstract base class for all pipelines
- GenerationParams: base generation parameters with validation
- GenerationResult: result container for pipeline outputs
- Image pipelines: Txt2Img, Img2Img, Inpainting, Upscaling
- Video pipelines: TextToVideo, ImageToVideo, FrameInterpolation
"""

from core.pipelines.base import BasePipeline, GenerationParams, GenerationResult
from core.pipelines.image.txt2img import Txt2ImgPipeline
from core.pipelines.image.img2img import Img2ImgPipeline
from core.pipelines.image.inpainting import InpaintingPipeline
from core.pipelines.image.upscaling import UpscalingPipeline
from core.pipelines.video.text_to_video import TextToVideoPipeline, TextToVideoParams
from core.pipelines.video.image_to_video import ImageToVideoPipeline, ImageToVideoParams
from core.pipelines.video.frame_interp import FrameInterpolationPipeline, FrameInterpolationParams

__all__ = [
    "BasePipeline",
    "GenerationParams",
    "GenerationResult",
    # Image pipelines
    "Txt2ImgPipeline",
    "Img2ImgPipeline",
    "InpaintingPipeline",
    "UpscalingPipeline",
    # Video pipelines
    "TextToVideoPipeline",
    "TextToVideoParams",
    "ImageToVideoPipeline",
    "ImageToVideoParams",
    "FrameInterpolationPipeline",
    "FrameInterpolationParams",
]
