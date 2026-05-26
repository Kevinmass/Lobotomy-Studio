"""
Generation endpoints for AI Studio Local API.

Provides:
- POST /generate: Generate images/videos from prompts
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException

from apps.api.deps import get_database, get_job_queue, get_worker_manager
from apps.api.schemas import GenerateRequest, GenerateResponse
from core.config import get_default_config
from core.scheduler import Job, JobStatus
from core.scheduler.queue import JobQueue
from core.storage import DatabaseManager
from core.storage.models import JobRecord

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/generate", tags=["Generation"])


@router.post("", response_model=GenerateResponse)
async def generate(
    req: GenerateRequest,
    job_queue: JobQueue = Depends(get_job_queue),
    db: DatabaseManager = Depends(get_database),
    worker: None = Depends(get_worker_manager),
) -> GenerateResponse:
    """Generate images or videos from a text prompt.

    Supports sync (blocking) and async (job queue) modes.
    In sync mode, requires PyTorch/Diffusers to be installed.
    In async mode, enqueues a job and returns immediately.
    """
    # Detect mode
    mode = req.mode or "txt2img"

    if req.async_mode:
        return _handle_async(req, mode, job_queue, db)
    else:
        return _handle_sync(req, mode)


def _handle_async(
    req: GenerateRequest,
    mode: str,
    job_queue: JobQueue,
    db: DatabaseManager,
) -> GenerateResponse:
    """Handle async generation by enqueuing a job."""
    job_params = {
        "prompt": req.prompt,
        "model_id": req.model,
        "mode": mode,
        "negative_prompt": req.negative_prompt,
        "width": req.width,
        "height": req.height,
        "num_inference_steps": req.steps,
        "guidance_scale": req.cfg_scale,
        "seed": req.seed,
        "batch_size": req.batch_size,
    }

    job = Job(
        prompt=req.prompt,
        model_id=req.model,
        pipeline_type=mode,
        negative_prompt=req.negative_prompt,
        width=req.width,
        height=req.height,
        num_inference_steps=req.steps,
        guidance_scale=req.cfg_scale,
        seed=req.seed,
        batch_size=req.batch_size,
        priority=5,
        max_retries=3,
    )

    job_queue.enqueue(job)

    # Persist to database
    record = JobRecord(
        id=job.id,
        status=JobStatus.QUEUED.value,
        prompt=job.prompt,
        model_id=job.model_id,
        pipeline_type=mode,
        priority=job.priority,
        max_retries=job.max_retries,
        negative_prompt=job.negative_prompt,
        width=job.width,
        height=job.height,
        num_inference_steps=job.num_inference_steps,
        guidance_scale=job.guidance_scale,
        seed=job.seed,
        batch_size=job.batch_size,
        params_json=json.dumps(job_params),
        created_at=job.created_at.isoformat(),
    )
    db.save_job(record)

    return GenerateResponse(
        job_id=job.id,
        status=JobStatus.QUEUED.value,
        message=f"Job queued. Use GET /jobs/{job.short_id} to check status.",
    )


def _handle_sync(req: GenerateRequest, mode: str) -> GenerateResponse:
    """Handle sync generation (requires PyTorch/Diffusers).

    Returns a 503 error if dependencies are not installed.
    """
    try:
        from core.inference.engine import InferenceEngine
    except ImportError as e:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Dependency error: {e}.\n"
                "PyTorch/Diffusers not installed. Cannot run sync generation.\n"
                "Install GPU dependencies with: pip install -r requirements/gpu.txt\n"
                "Or use async_mode=true to queue the job."
            ),
        )

    try:
        from core.pipelines.base import GenerationParams
        from core.storage.output import OutputManager
        import time

        config = get_default_config()
        engine = InferenceEngine(config=config)
        output_manager = OutputManager(config=config)

        # Ensure both torch and diffusers are available for sync execution
        if not engine.model_loader._torch_available or not engine.model_loader._diffusers_available:
            raise HTTPException(
                status_code=503,
                detail=(
                    "PyTorch and/or Diffusers are not installed. Cannot run sync generation.\n"
                    "Install GPU dependencies with: pip install -r requirements/gpu.txt\n"
                    "Or use async_mode=true to queue the job."
                ),
            )

        # Build params
        params = GenerationParams(
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            width=req.width,
            height=req.height,
            num_inference_steps=req.steps,
            guidance_scale=req.cfg_scale,
            seed=req.seed,
            batch_size=req.batch_size,
        )
        params.validate()

        # Look up model
        model_cfg = engine.registry.get_model(req.model)
        if model_cfg is None:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown model '{req.model}'. Use GET /models to see available models.",
            )

        # Load and run
        pipeline_obj = engine.model_loader.load_model(req.model)
        import torch

        generator = None
        if params.seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(params.seed)

        kwargs = {
            "num_inference_steps": params.num_inference_steps,
            "guidance_scale": params.guidance_scale,
            "num_images_per_prompt": params.batch_size,
            "prompt": params.prompt,
            "width": params.width,
            "height": params.height,
        }
        if params.negative_prompt:
            kwargs["negative_prompt"] = params.negative_prompt
        if generator is not None:
            kwargs["generator"] = generator

        start = time.time()
        result = pipeline_obj(**kwargs)
        elapsed = time.time() - start

        images = result.images if hasattr(result, "images") else []
        if not images:
            raise HTTPException(status_code=500, detail="No images were generated.")

        saved_paths = output_manager.save_images(
            images, subdir=f"{mode}/{req.model}"
        )

        return GenerateResponse(
            status="completed",
            images=[str(p) for p in saved_paths],
            metadata={
                "pipeline": mode,
                "model": req.model,
                "prompt": params.prompt,
                "width": params.width,
                "height": params.height,
                "steps": params.num_inference_steps,
                "seed": params.seed,
            },
            elapsed_seconds=round(elapsed, 2),
            message=f"Generated {len(images)} image(s) in {elapsed:.2f}s",
        )

    except ImportError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Dependency error: {e}. Install GPU dependencies or use async_mode=true.",
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))