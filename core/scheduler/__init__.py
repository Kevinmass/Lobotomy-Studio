"""
Job queue, worker management, and task scheduling for AI Studio Local.

Provides:
- Job: dataclass representing a generation task
- JobStatus: enum for job lifecycle states
- JobQueue: thread-safe priority queue
- WorkerManager: background thread workers
- RetryPolicy: exponential backoff retry logic
"""

from core.scheduler.job import Job, JobError, JobNotFoundError, JobCancellationError, JobStatus
from core.scheduler.queue import JobQueue
from core.scheduler.retry import RetryPolicy, with_retry
from core.scheduler.worker import WorkerManager

__all__ = [
    "Job",
    "JobStatus",
    "JobError",
    "JobNotFoundError",
    "JobCancellationError",
    "JobQueue",
    "WorkerManager",
    "RetryPolicy",
    "with_retry",
]