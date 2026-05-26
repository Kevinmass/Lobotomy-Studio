"""
Job management endpoints for AI Studio Local API.

Provides:
- GET /jobs: List jobs
- GET /jobs/{job_id}: Get job details
- POST /jobs/{job_id}/cancel: Cancel a job
"""

from __future__ import annotations

import json
import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException

from apps.api.deps import get_database, get_job_queue, get_worker_manager
from apps.api.schemas import CancelJobResponse, JobInfo, JobListResponse
from core.scheduler import JobStatus
from core.scheduler.job import JobNotFoundError, JobCancellationError
from core.scheduler.queue import JobQueue
from core.storage import DatabaseManager

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/jobs", tags=["Jobs"])


@router.get("", response_model=JobListResponse)
async def list_jobs(
    status: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
    job_queue: JobQueue = Depends(get_job_queue),
) -> JobListResponse:
    """List all jobs, optionally filtered by status."""
    status_filter = None
    if status:
        try:
            status_filter = JobStatus(status)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid status '{status}'. Valid: {[s.value for s in JobStatus]}",
            )

    jobs = job_queue.list_jobs(
        status_filter=status_filter,
        limit=limit,
        offset=offset,
    )

    job_list = [
        JobInfo(
            id=j.id,
            short_id=j.short_id,
            status=j.status.value,
            prompt=j.prompt,
            model_id=j.model_id,
            pipeline_type=j.pipeline_type,
            width=j.width,
            height=j.height,
            created_at=j.created_at.isoformat(),
            started_at=j.started_at.isoformat() if j.started_at else None,
            completed_at=j.completed_at.isoformat() if j.completed_at else None,
            elapsed_seconds=j.elapsed_seconds,
            error=j.error,
            result_images=[],
        )
        for j in jobs
    ]

    return JobListResponse(jobs=job_list, total=len(job_list))


@router.get("/{job_id}", response_model=JobInfo)
async def get_job(
    job_id: str,
    job_queue: JobQueue = Depends(get_job_queue),
    db: DatabaseManager = Depends(get_database),
) -> JobInfo:
    """Get detailed information about a specific job."""
    # Try in-memory queue first
    try:
        job = job_queue.get_job(job_id)
        result_images = []
        return JobInfo(
            id=job.id,
            short_id=job.short_id,
            status=job.status.value,
            prompt=job.prompt,
            model_id=job.model_id,
            pipeline_type=job.pipeline_type,
            width=job.width,
            height=job.height,
            created_at=job.created_at.isoformat(),
            started_at=job.started_at.isoformat() if job.started_at else None,
            completed_at=job.completed_at.isoformat() if job.completed_at else None,
            elapsed_seconds=job.elapsed_seconds,
            error=job.error,
            result_images=result_images,
        )
    except JobNotFoundError:
        pass

    # Fall back to database
    record = db.get_job(job_id)
    if record is None:
        # Try short ID
        all_jobs = db.list_jobs(limit=1000)
        for r in all_jobs:
            if r.id.startswith(job_id):
                record = r
                break

    if record is None:
        raise HTTPException(
            status_code=404,
            detail=f"Job '{job_id}' not found.",
        )

    result_images = []
    if record.result_images:
        try:
            result_images = json.loads(record.result_images)
        except (json.JSONDecodeError, TypeError):
            result_images = [record.result_images] if record.result_images else []

    return JobInfo(
        id=record.id,
        short_id=record.id[:8],
        status=record.status,
        prompt=record.prompt,
        model_id=record.model_id,
        pipeline_type=record.pipeline_type,
        width=record.width,
        height=record.height,
        created_at=record.created_at,
        started_at=record.started_at,
        completed_at=record.completed_at,
        elapsed_seconds=record.elapsed_seconds,
        error=record.error,
        result_images=result_images,
    )


@router.post("/{job_id}/cancel", response_model=CancelJobResponse)
async def cancel_job(
    job_id: str,
    job_queue: JobQueue = Depends(get_job_queue),
) -> CancelJobResponse:
    """Cancel a pending or queued job."""
    try:
        job = job_queue.cancel_job(job_id)
        return CancelJobResponse(
            job_id=job.short_id,
            status="cancelled",
            message=f"Job {job.short_id} cancelled successfully.",
        )
    except JobNotFoundError:
        raise HTTPException(
            status_code=404,
            detail=f"Job '{job_id}' not found.",
        )
    except JobCancellationError as e:
        raise HTTPException(
            status_code=409,
            detail=str(e),
        )