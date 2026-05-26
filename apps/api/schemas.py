"""
Pydantic schemas for the AI Studio Local API.

Defines request/response models for all API endpoints.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ──────────────────────────────────────────────
# Health
# ──────────────────────────────────────────────


class HealthResponse(BaseModel):
    """Response for the health check endpoint."""

    status: str = Field("ok", description="Service status")
    version: str = Field("0.1.0", description="Application version")
    pipelines: List[str] = Field(default_factory=list, description="Registered pipeline types")
    models_count: int = Field(0, description="Number of registered models")


# ──────────────────────────────────────────────
# Generate
# ──────────────────────────────────────────────


class GenerateRequest(BaseModel):
    """Request body for image/video generation."""

    prompt: str = Field(..., description="Text prompt for generation", min_length=1)
    model: str = Field("sd-turbo", description="Model ID or alias")
    mode: Optional[str] = Field(
        None,
        description="Pipeline mode (txt2img, img2img, inpainting, upscaling, video)",
    )
    negative_prompt: Optional[str] = Field(None, description="Negative prompt")
    width: int = Field(512, ge=64, le=4096, description="Output width")
    height: int = Field(512, ge=64, le=4096, description="Output height")
    steps: int = Field(30, ge=1, le=150, description="Number of inference steps")
    cfg_scale: float = Field(7.0, ge=1.0, le=20.0, description="CFG guidance scale")
    seed: Optional[int] = Field(None, description="Random seed for reproducibility")
    batch_size: int = Field(1, ge=1, le=64, description="Number of images to generate")
    async_mode: bool = Field(False, description="Run asynchronously (queued as job)")
    workflow: Optional[str] = Field(None, description="Path to workflow JSON file")

    # Image-specific
    image: Optional[str] = Field(None, description="Base64-encoded input image")
    mask: Optional[str] = Field(None, description="Base64-encoded mask image")
    strength: Optional[float] = Field(None, ge=0.0, le=1.0, description="Img2img strength")
    upscale_factor: Optional[int] = Field(None, ge=2, le=4, description="Upscaling factor")

    # Video-specific
    num_frames: Optional[int] = Field(None, ge=1, le=128, description="Number of video frames")
    fps: Optional[int] = Field(None, ge=1, le=60, description="Frames per second")


class GenerateResponse(BaseModel):
    """Response for a generation request."""

    job_id: Optional[str] = Field(None, description="Job ID (for async mode)")
    status: str = Field(..., description="Generation status")
    images: List[str] = Field(default_factory=list, description="Paths to generated images")
    videos: List[str] = Field(default_factory=list, description="Paths to generated videos")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Generation metadata")
    elapsed_seconds: Optional[float] = Field(None, description="Generation time")
    message: Optional[str] = Field(None, description="Status message")


# ──────────────────────────────────────────────
# Models
# ──────────────────────────────────────────────


class ModelInfo(BaseModel):
    """Information about a registered model."""

    id: str = Field(..., description="Model identifier")
    repo_id: str = Field(..., description="Hugging Face repository ID")
    pipeline_type: str = Field(..., description="Type of pipeline")
    default: bool = Field(False, description="Whether this is the default model")
    variant: Optional[str] = Field(None, description="Model variant (e.g. fp16)")
    max_batch_size: int = Field(1, description="Maximum batch size")
    allow_quantization: bool = Field(True, description="Whether int8 quantization is allowed")
    loras: List[Dict[str, Any]] = Field(default_factory=list, description="Recommended LoRAs")
    embeddings: List[Dict[str, Any]] = Field(default_factory=list, description="Recommended embeddings")


class ModelListResponse(BaseModel):
    """Response for listing models."""

    models: List[ModelInfo] = Field(..., description="List of available models")
    total: int = Field(0, description="Total number of models")


# ──────────────────────────────────────────────
# Jobs
# ──────────────────────────────────────────────


class JobInfo(BaseModel):
    """Information about a generation job."""

    id: str = Field(..., description="Job ID")
    short_id: str = Field(..., description="First 8 characters of job ID")
    status: str = Field(..., description="Job status")
    prompt: str = Field(..., description="Generation prompt")
    model_id: str = Field(..., description="Model ID")
    pipeline_type: str = Field(..., description="Pipeline type")
    width: int = Field(512, description="Output width")
    height: int = Field(512, description="Output height")
    created_at: str = Field(..., description="Creation timestamp")
    started_at: Optional[str] = Field(None, description="Start timestamp")
    completed_at: Optional[str] = Field(None, description="Completion timestamp")
    elapsed_seconds: Optional[float] = Field(None, description="Elapsed time")
    error: Optional[str] = Field(None, description="Error message if failed")
    result_images: List[str] = Field(default_factory=list, description="Result image paths")


class JobListResponse(BaseModel):
    """Response for listing jobs."""

    jobs: List[JobInfo] = Field(..., description="List of jobs")
    total: int = Field(0, description="Total number of jobs")


class CancelJobResponse(BaseModel):
    """Response for cancelling a job."""

    job_id: str = Field(..., description="Cancelled job ID")
    status: str = Field("cancelled", description="New job status")
    message: str = Field("Job cancelled successfully", description="Status message")


# ──────────────────────────────────────────────
# Workflows
# ──────────────────────────────────────────────


class WorkflowRunRequest(BaseModel):
    """Request to execute a workflow."""

    workflow_path: str = Field(..., description="Path to workflow JSON file")
    async_mode: bool = Field(False, description="Run asynchronously")


class WorkflowRunResponse(BaseModel):
    """Response for workflow execution."""

    job_id: Optional[str] = Field(None, description="Job ID (for async mode)")
    status: str = Field(..., description="Execution status")
    images: List[str] = Field(default_factory=list, description="Generated image paths")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Execution metadata")
    message: Optional[str] = Field(None, description="Status message")


class WorkflowExample(BaseModel):
    """Information about an example workflow."""

    path: str = Field(..., description="Path to workflow file")
    name: str = Field(..., description="Workflow name")
    description: str = Field("", description="Workflow description")


class WorkflowListResponse(BaseModel):
    """Response for listing example workflows."""

    workflows: List[WorkflowExample] = Field(..., description="List of example workflows")


# ──────────────────────────────────────────────
# Error
# ──────────────────────────────────────────────


class ErrorResponse(BaseModel):
    """Standard error response."""

    detail: str = Field(..., description="Error description")
    error_code: Optional[str] = Field(None, description="Machine-readable error code")