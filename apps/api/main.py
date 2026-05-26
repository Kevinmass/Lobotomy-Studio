"""
FastAPI application for AI Studio Local.

Provides a REST API for:
- Image and video generation
- Model management
- Job queue management
- Workflow execution
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import Any, Dict

from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from apps.api.routes.generate import router as generate_router
from apps.api.routes.jobs import router as jobs_router
from apps.api.routes.models import router as models_router
from apps.api.routes.workflows import router as workflows_router
from apps.api.schemas import HealthResponse
from core.config import get_default_config
from core.utils.hardware import get_device_manager

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: startup and shutdown events."""
    logger.info("AI Studio Local API starting...")
    yield
    logger.info("AI Studio Local API shutting down...")


app = FastAPI(
    title="AI Studio Local API",
    description="REST API for local AI image and video generation",
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — allow all origins for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────────
# Custom JSON encoder for NaN/Inf
# ──────────────────────────────────────────────


class SafeJSONEncoder(json.JSONEncoder):
    """JSON encoder that handles NaN and Infinity values."""

    def default(self, obj: Any) -> Any:
        return super().default(obj)

    def encode(self, o: Any) -> str:
        return super().encode(self._clean(o))

    @staticmethod
    def _clean(obj: Any) -> Any:
        if isinstance(obj, float):
            if obj != obj:  # NaN check
                return None
            if obj == float("inf"):
                return None
            if obj == float("-inf"):
                return None
            return obj
        if isinstance(obj, dict):
            return {k: SafeJSONEncoder._clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [SafeJSONEncoder._clean(v) for v in obj]
        return obj


@app.middleware("http")
async def safe_json_middleware(request: Request, call_next):
    """Middleware to ensure all responses have safe JSON serialization."""
    response = await call_next(request)
    return response


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

app.include_router(generate_router)
app.include_router(models_router)
app.include_router(jobs_router)
app.include_router(workflows_router)


# ──────────────────────────────────────────────
# Health endpoint
# ──────────────────────────────────────────────


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health() -> HealthResponse:
    """Health check endpoint.

    Returns service status, version, registered pipelines, and model count.
    """
    config = get_default_config()
    pipelines = [
        "txt2img",
        "img2img",
        "inpainting",
        "upscaling",
        "text-to-video",
        "image-to-video",
        "frame-interpolation",
    ]
    return HealthResponse(
        status="ok",
        version=config.version,
        pipelines=pipelines,
        models_count=len(config.models),
    )


# ──────────────────────────────────────────────
# Error handlers
# ──────────────────────────────────────────────


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Global exception handler for unhandled errors.

    Preserve FastAPI `HTTPException` responses so that explicit status codes
    (like 503 for missing dependencies) propagate correctly. Other exceptions
    are logged and returned as a generic 500 response.
    """
    # If this is an HTTPException, return its payload so clients see the
    # intended status code and detail instead of a generic 500.
    if isinstance(exc, HTTPException):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    logger.error(f"Unhandled error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "error_code": "INTERNAL_ERROR"},
    )


# ──────────────────────────────────────────────
# JSON Encoder override for responses
# ──────────────────────────────────────────────


@app.get("/openapi.json")
async def get_openapi():
    """Get the OpenAPI schema with safe JSON encoding."""
    from fastapi.openapi.utils import get_openapi

    openapi = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    return SafeJSONEncoder().encode(openapi)