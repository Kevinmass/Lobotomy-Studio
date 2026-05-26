"""
Workflow execution endpoints for AI Studio Local API.

Provides:
- POST /workflows/run: Execute a workflow
- GET /workflows/examples: List example workflows
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException

from apps.api.deps import get_database, get_job_queue, get_worker_manager
from apps.api.schemas import (
    WorkflowExample,
    WorkflowListResponse,
    WorkflowRunRequest,
    WorkflowRunResponse,
)
from core.config import get_default_config
from core.scheduler import Job, JobStatus
from core.scheduler.queue import JobQueue
from core.storage import DatabaseManager
from core.storage.models import JobRecord

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/workflows", tags=["Workflows"])

# Known workflow examples directory
WORKFLOWS_DIR = Path("workflows")


def _get_workflow_examples() -> list[WorkflowExample]:
    """Discover example workflow JSON files."""
    if not WORKFLOWS_DIR.exists():
        return []

    examples = []
    for ext in ("*.json",):
        for fpath in sorted(WORKFLOWS_DIR.rglob(ext)):
            relative = fpath.relative_to(WORKFLOWS_DIR)
            examples.append(
                WorkflowExample(
                    path=str(fpath),
                    name=relative.stem.replace("_", " ").replace("-", " ").title(),
                    description=f"Workflow: {relative.stem}",
                )
            )
    return examples


@router.post("/run", response_model=WorkflowRunResponse)
async def run_workflow(
    req: WorkflowRunRequest,
    job_queue: JobQueue = Depends(get_job_queue),
    db: DatabaseManager = Depends(get_database),
    worker: None = Depends(get_worker_manager),
) -> WorkflowRunResponse:
    """Execute a workflow JSON file.

    In async mode, enqueues a job and returns immediately.
    In sync mode, requires PyTorch/Diffusers to be installed.
    """
    # Validate workflow file exists
    workflow_path = Path(req.workflow_path)
    if not workflow_path.exists():
        raise HTTPException(
            status_code=400,
            detail=f"Workflow file not found: {req.workflow_path}",
        )

    # Load workflow to validate JSON
    try:
        with open(workflow_path, "r") as f:
            workflow_data = json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid workflow file: {e}",
        )

    if "nodes" not in workflow_data:
        raise HTTPException(
            status_code=400,
            detail="Workflow file must contain a 'nodes' key",
        )

    if req.async_mode:
        # Enqueue as a workflow job
        job = Job(
            prompt=f"Workflow: {workflow_path.stem}",
            model_id="sd-turbo",
            pipeline_type="workflow",
            workflow_path=str(workflow_path),
            priority=5,
            max_retries=3,
        )

        job_queue.enqueue(job)

        record = JobRecord(
            id=job.id,
            status=JobStatus.QUEUED.value,
            prompt=job.prompt,
            model_id=job.model_id,
            pipeline_type="workflow",
            priority=job.priority,
            max_retries=job.max_retries,
            workflow_path=str(workflow_path),
            params_json=json.dumps({"workflow_path": str(workflow_path)}),
            created_at=job.created_at.isoformat(),
        )
        db.save_job(record)

        return WorkflowRunResponse(
            job_id=job.id,
            status=JobStatus.QUEUED.value,
            message=f"Workflow queued. Use GET /jobs/{job.short_id} to check status.",
        )

    else:
        # Sync execution
        try:
            from core.workflows.engine import WorkflowEngine
            from core.workflows.serializer import serialize_workflow
            from core.storage.output import OutputManager
            import time

            config = get_default_config()
            output_manager = OutputManager(config=config)

            engine = WorkflowEngine(str(workflow_path))
            start = time.time()
            result = engine.execute()
            elapsed = time.time() - start

            serialized = serialize_workflow(result)

            # Save any generated images
            saved_paths = []
            for i, img in enumerate(result.images):
                path = output_manager.save_image(
                    img,
                    metadata=result.metadata,
                    filename=f"workflow_{workflow_path.stem}_{i}.png",
                )
                saved_paths.append(str(path))

            return WorkflowRunResponse(
                status="completed",
                images=saved_paths or serialized.get("images", []),
                metadata=serialized.get("metadata", {}),
                message=f"Workflow completed in {elapsed:.2f}s",
            )

        except ImportError as e:
            raise HTTPException(
                status_code=503,
                detail=f"Dependency error: {e}",
            )
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Workflow execution failed: {e}",
            )


@router.get("/examples", response_model=WorkflowListResponse)
async def list_workflow_examples() -> WorkflowListResponse:
    """List available example workflow files."""
    examples = _get_workflow_examples()
    return WorkflowListResponse(workflows=examples)