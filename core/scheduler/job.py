"""
Job data model for AI Studio Local.

Defines the Job dataclass and status enum that represent
a single generation task in the queue system.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, Optional

from core.pipelines.base import GenerationResult


class JobStatus(str, Enum):
    """Possible states for a job in the queue system.

    Lifecycle:
        PENDING -> QUEUED -> RUNNING -> COMPLETED
                                    |-> FAILED
        PENDING/QUEUED -> CANCELLED
    """

    PENDING = "pending"
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobError(Exception):
    """Base exception for job-related errors."""


class JobNotFoundError(JobError):
    """Raised when a job ID is not found."""


class JobCancellationError(JobError):
    """Raised when a job cannot be cancelled (e.g. already running)."""


@dataclass
class Job:
    """Represents a single generation job in the queue.

    A job encapsulates everything needed to run a generation task:
    pipeline type, model, parameters, and tracks its lifecycle status.

    Fields prefixed with underscore are runtime-only and not persisted.
    """

    # --- Generation parameters ---
    prompt: str
    model_id: str
    pipeline_type: str = "txt2img"
    params: Dict[str, Any] = field(default_factory=dict)
    priority: int = 5
    max_retries: int = 3
    workflow_path: Optional[str] = None
    negative_prompt: Optional[str] = None
    width: int = 512
    height: int = 512
    num_inference_steps: int = 30
    guidance_scale: float = 7.0
    seed: Optional[int] = None
    batch_size: int = 1

    # --- Runtime fields (set by the system) ---
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    status: JobStatus = JobStatus.PENDING
    retry_count: int = 0
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    result: Optional[GenerationResult] = None
    error: Optional[str] = None

    def __post_init__(self) -> None:
        """Validate fields after initialization."""
        if self.priority < 0 or self.priority > 10:
            raise ValueError(f"Priority must be between 0 and 10, got {self.priority}")
        if self.max_retries < 0 or self.max_retries > 10:
            raise ValueError(f"max_retries must be between 0 and 10, got {self.max_retries}")
        if not self.prompt or not self.prompt.strip():
            raise ValueError("Prompt cannot be empty")
        if self.width < 64 or self.width > 4096:
            raise ValueError(f"Width must be between 64 and 4096, got {self.width}")
        if self.height < 64 or self.height > 4096:
            raise ValueError(f"Height must be between 64 and 4096, got {self.height}")

    @property
    def elapsed_seconds(self) -> Optional[float]:
        """Time elapsed since the job started, or total duration if completed."""
        if self.started_at is None:
            return None
        end = self.completed_at or datetime.now()
        return (end - self.started_at).total_seconds()

    @property
    def is_finished(self) -> bool:
        """Check if the job has reached a terminal state."""
        return self.status in (
            JobStatus.COMPLETED,
            JobStatus.FAILED,
            JobStatus.CANCELLED,
        )

    @property
    def short_id(self) -> str:
        """Return the first 8 characters of the job ID for display."""
        return self.id[:8]