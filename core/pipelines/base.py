"""
Base pipeline abstraction for AI Studio Local. 

Defines the interface that all pipelines must implement. 
Provides common functionality for parameter validation and progress tracking. 
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    """Result of a pipeline generation call."""

    images: List[Any] = field(default_factory=list)
    """List of generated images (PIL Image or numpy arrays)."""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """Generation metadata (prompt, seed, parameters, etc.)."""

    videos: List[Any] = field(default_factory=list)
    """List of generated videos (for video pipelines)."""

    elapsed_seconds: float = 0.0
    """Time taken for generation in seconds."""


@dataclass
class GenerationParams:
    """Base parameters for generation. 

    Pipeline-specific parameters should extend this dataclass. 
    """

    prompt: str = ""
    negative_prompt: Optional[str] = None
    width: int = 512
    height: int = 512
    num_inference_steps: int = 30
    guidance_scale: float = 7.0
    seed: Optional[int] = None
    batch_size: int = 1

    def validate(self) -> None:
        """Validate generation parameters. 

        Raises:
            ValueError: If parameters are invalid.
        """
        if not self.prompt or not self.prompt.strip():
            raise ValueError("Prompt cannot be empty")
        if self.width < 64 or self.width > 4096:
            raise ValueError(f"Width must be between 64 and 4096, got {self.width}")
        if self.height < 64 or self.height > 4096:
            raise ValueError(f"Height must be between 64 and 4096, got {self.height}")
        if self.width % 8 != 0:
            raise ValueError(f"Width must be multiple of 8, got {self.width}")
        if self.height % 8 != 0:
            raise ValueError(f"Height must be multiple of 8, got {self.height}")
        if self.num_inference_steps < 1 or self.num_inference_steps > 150:
            raise ValueError(
                f"Steps must be between 1 and 150, got {self.num_inference_steps}"
            )
        if self.guidance_scale < 1.0 or self.guidance_scale > 20.0:
            raise ValueError(
                f"Guidance scale must be between 1.0 and 20.0, got {self.guidance_scale}"
            )
        if self.batch_size < 1 or self.batch_size > 64:
            raise ValueError(
                f"Batch size must be between 1 and 64, got {self.batch_size}"
            )


class BasePipeline(ABC):
    """Abstract base class for all generation pipelines. 

    Subclasses must implement:
    - _run() : perform the actual generation
    - pipeline_type : return the PipelineType enum value

    Subclasses may override:
    - validate_params() : custom parameter validation
    """

    @property
    @abstractmethod
    def pipeline_type(self) -> str:
        """Return the pipeline type identifier (e.g. 'txt2img')."""
        ...

    @abstractmethod
    def _run(self, params: GenerationParams) -> GenerationResult:
        """Execute the generation. 

        Args:
            params: Validated generation parameters.

        Returns:
            GenerationResult with generated outputs and metadata.
        """
        ...

    def generate(self, params: GenerationParams) -> GenerationResult:
        """Generate output from parameters. 

        Validates parameters, executes generation, and returns results. 

        Args:
            params: Generation parameters.

        Returns:
            GenerationResult with outputs and metadata.

        Raises:
            ValueError: If parameters are invalid.
        """
        self.validate_params(params)
        return self._run(params)

    def validate_params(self, params: GenerationParams) -> None:
        """Validate generation parameters. 

        Calls params.validate() and can be overridden for additional checks. 

        Args:
            params: Generation parameters to validate.

        Raises:
            ValueError: If parameters are invalid.
        """
        params.validate()

    def execute_step(self, params: GenerationParams) -> GenerationResult:
        """Execute the generation step with the given parameters.

        This method provides a unified interface that can be called by
        workflow nodes to perform generation. It performs parameter validation
        and then delegates to the concrete ``_run`` implementation.

        Args:
            params: Validated generation parameters.

        Returns:
            GenerationResult containing the generated outputs and metadata.
        """
        self.validate_params(params)
        return self._run(params)