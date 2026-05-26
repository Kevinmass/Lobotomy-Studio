"""
Inference Engine for AI Studio Local.

Orchestrates model loading and pipeline execution.
Acts as the central coordinator between models, pipelines, and output storage.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from core.config import AppConfig, PipelineType, get_default_config
from core.models.loader import ModelLoader
from core.models.registry import ModelRegistry
from core.pipelines.base import BasePipeline, GenerationParams, GenerationResult
from core.pipelines.image.txt2img import Txt2ImgPipeline
from core.pipelines.image.img2img import Img2ImgPipeline, Img2ImgParams
from core.pipelines.image.inpainting import InpaintingPipeline, InpaintingParams
from core.pipelines.image.upscaling import UpscalingPipeline, UpscalingParams
from core.pipelines.video.text_to_video import TextToVideoPipeline, TextToVideoParams
from core.pipelines.video.image_to_video import ImageToVideoPipeline, ImageToVideoParams
from core.pipelines.video.frame_interp import FrameInterpolationPipeline, FrameInterpolationParams
from core.utils.hardware import DeviceManager, get_device_manager

logger = logging.getLogger(__name__)


class InferenceEngine:
    """Central orchestration engine for inference.

    Manages:
    - Model loading via ModelLoader
    - Pipeline selection and instantiation
    - Configuration resolution (hardware, defaults)
    """

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        device_manager: Optional[DeviceManager] = None,
    ) -> None:
        """Initialize the inference engine.

        Args:
            config: Optional AppConfig. Uses default if None.
            device_manager: Optional DeviceManager. Uses default if None.
        """
        self._config = config or get_default_config()
        self._device_manager = device_manager or get_device_manager()
        self._model_loader = ModelLoader(self._config, self._device_manager)
        self._registry = ModelRegistry(self._config)

        # Registered pipeline instances
        self._pipelines: Dict[str, BasePipeline] = {}

        # Register built-in pipelines
        self._register_builtin_pipelines()

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    def generate(
        self,
        params: GenerationParams,
        pipeline_type: Optional[str] = None,
    ) -> GenerationResult:
        """Run generation using the appropriate pipeline.

        Args:
            params: Generation parameters.
            pipeline_type: Override pipeline type. If None, auto-detects from model.

        Returns:
            GenerationResult with generated outputs.

        Raises:
            ValueError: If no pipeline is available for the given type.
        """
        resolved_type = pipeline_type or self._detect_pipeline_type(params)
        pipeline = self._pipelines.get(resolved_type)

        if pipeline is None:
            available = list(self._pipelines.keys())
            raise ValueError(
                f"No pipeline registered for type '{resolved_type}'. "
                f"Available: {available}"
            )

        logger.info(f"Running pipeline '{resolved_type}'")
        return pipeline.generate(params)

    def register_pipeline(self, pipeline_type: str, pipeline: BasePipeline) -> None:
        """Register a custom pipeline.

        Args:
            pipeline_type: Pipeline type identifier.
            pipeline: Pipeline instance.
        """
        self._pipelines[pipeline_type] = pipeline
        logger.info(f"Registered pipeline: {pipeline_type}")

    def get_available_pipelines(self) -> Dict[str, str]:
        """Get all registered pipelines with their types.

        Returns:
            Dict mapping pipeline type to class name.
        """
        return {
            ptype: type(pipeline).__name__
            for ptype, pipeline in self._pipelines.items()
        }

    @property
    def model_loader(self) -> ModelLoader:
        """Get the model loader instance."""
        return self._model_loader

    @property
    def registry(self) -> ModelRegistry:
        """Get the model registry instance."""
        return self._registry

    # ──────────────────────────────────────────
    # Internal
    # ──────────────────────────────────────────

    def _register_builtin_pipelines(self) -> None:
        """Register all built-in pipelines."""
        self._pipelines[PipelineType.TXT2IMG.value] = Txt2ImgPipeline(
            self._model_loader
        )
        self._pipelines[PipelineType.IMG2IMG.value] = Img2ImgPipeline(
            self._model_loader
        )
        self._pipelines[PipelineType.INPAINTING.value] = InpaintingPipeline(
            self._model_loader
        )
        self._pipelines[PipelineType.UPSCALING.value] = UpscalingPipeline(
            self._model_loader
        )

    def _detect_pipeline_type(self, params: GenerationParams) -> str:
        """Auto-detect pipeline type from params.

        Detection logic:
        - UpscalingParams with image -> upscaling
        - InpaintingParams with image + mask -> inpainting
        - Img2ImgParams with image -> img2img
        - Otherwise -> txt2img

        Args:
            params: Generation parameters.

        Returns:
            Pipeline type string.
        """
        if isinstance(params, UpscalingParams) and params.image is not None:
            return PipelineType.UPSCALING.value
        if isinstance(params, InpaintingParams) and params.image is not None and params.mask_image is not None:
            return PipelineType.INPAINTING.value
        if isinstance(params, Img2ImgParams) and params.image is not None:
            return PipelineType.IMG2IMG.value
        return PipelineType.TXT2IMG.value