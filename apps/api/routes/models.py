"""
Model management endpoints for AI Studio Local API.

Provides:
- GET /models: List available models
- GET /models/{model_id}: Get model details
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException

from apps.api.schemas import ModelInfo, ModelListResponse
from core.config import get_default_config
from core.models.registry import ModelRegistry

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/models", tags=["Models"])


def _get_registry() -> ModelRegistry:
    """Get a configured ModelRegistry instance."""
    config = get_default_config()
    return ModelRegistry(config)


@router.get("", response_model=ModelListResponse)
async def list_models(
    pipeline: Optional[str] = None,
) -> ModelListResponse:
    """List all available models, optionally filtered by pipeline type."""
    registry = _get_registry()
    from core.config import PipelineType

    pipeline_filter = None
    if pipeline:
        try:
            pipeline_filter = PipelineType(pipeline)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown pipeline type '{pipeline}'. Available: {', '.join(p.value for p in PipelineType)}",
            )

    models = registry.list_models(pipeline_type=pipeline_filter)

    model_list = [
        ModelInfo(
            id=m.id,
            repo_id=m.repo_id,
            pipeline_type=m.pipeline_type.value,
            default=m.default,
            variant=m.variant,
            max_batch_size=m.max_batch_size,
            allow_quantization=m.allow_quantization,
            loras=registry.get_recommended_loras(m.id),
            embeddings=registry.get_recommended_embeddings(m.id),
        )
        for m in models
    ]

    return ModelListResponse(models=model_list, total=len(model_list))


@router.get("/{model_id}", response_model=ModelInfo)
async def get_model(model_id: str) -> ModelInfo:
    """Get detailed information about a specific model."""
    registry = _get_registry()
    model = registry.get_model(model_id)

    if model is None:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_id}' not found. Use GET /models to see available models.",
        )

    return ModelInfo(
        id=model.id,
        repo_id=model.repo_id,
        pipeline_type=model.pipeline_type.value,
        default=model.default,
        variant=model.variant,
        max_batch_size=model.max_batch_size,
        allow_quantization=model.allow_quantization,
        loras=registry.get_recommended_loras(model.id),
        embeddings=registry.get_recommended_embeddings(model.id),
    )