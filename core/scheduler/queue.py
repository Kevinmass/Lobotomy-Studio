"""
Job queue implementation for AI Studio Local.

Provides a thread-safe priority queue for managing generation jobs,
with support for priority ordering, cancellation, and status tracking.
"""

from __future__ import annotations

import heapq
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Dict, List, Optional

from core.scheduler.job import (
    Job,
    JobCancellationError,
    JobNotFoundError,
    JobStatus,
)
from core.scheduler.retry import RetryPolicy

logger = logging.getLogger(__name__)


class JobQueue:
    """Thread-safe job queue with priority support.

    Manages:
    - Enqueuing jobs with priority levels (0=highest, 10=lowest)
    - Dequeuing the highest-priority pending job
    - Job status tracking and listing
    - Job cancellation
    - Event-based notification when jobs are added
    """

    def __init__(
        self,
        max_size: int = 100,
        retry_policy: Optional[RetryPolicy] = None,
    ) -> None:
        """Initialize the job queue.

        Args:
            max_size: Maximum number of jobs that can be queued.
            retry_policy: Optional retry policy for failed jobs.
        """
        self._max_size = max_size
        self._retry_policy = retry_policy or RetryPolicy()

        # Thread safety
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)

        # Priority queue: tuple (priority, created_at, job_id, job)
        self._queue: List[_PriorityEntry] = []
        # Fast lookup by job ID
        self._jobs: Dict[str, Job] = {}

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    def enqueue(self, job: Job) -> Job:
        """Add a job to the queue.

        Args:
            job: The job to enqueue.

        Returns:
            The enqueued job (with updated status).

        Raises:
            ValueError: If the queue is full or a job with the same ID exists.
        """
        with self._lock:
            if len(self._jobs) >= self._max_size:
                raise ValueError(
                    f"Queue is full (max_size={self._max_size}). "
                    f"Cancel or wait for jobs to complete."
                )

            if job.id in self._jobs:
                raise ValueError(f"Job {job.short_id} already exists in queue.")

            job.status = JobStatus.QUEUED
            entry = _PriorityEntry(
                priority=job.priority,
                created_at=job.created_at,
                job_id=job.id,
                job=job,
            )
            heapq.heappush(self._queue, entry)
            self._jobs[job.id] = job

            logger.info(
                f"Job {job.short_id} enqueued (priority={job.priority}, "
                f"pipeline={job.pipeline_type})"
            )
            self._not_empty.notify()

        return job

    def dequeue(self) -> Optional[Job]:
        """Remove and return the highest-priority pending job.

        Returns:
            The next job to process, or None if the queue is empty.
        """
        with self._lock:
            while self._queue:
                entry = heapq.heappop(self._queue)
                job = entry.job

                # Skip cancelled jobs that were still in the heap
                if job.status == JobStatus.CANCELLED:
                    continue

                if job.status == JobStatus.QUEUED:
                    job.status = JobStatus.RUNNING
                    job.started_at = datetime.now()
                    logger.info(f"Job {job.short_id} dequeued for processing")
                    return job

                # Job is in unexpected state — re-queue? Skip it.
                logger.warning(
                    f"Job {job.short_id} has unexpected status {job.status} — skipping"
                )

            return None

    def get_job(self, job_id: str) -> Job:
        """Get a job by ID.

        Args:
            job_id: The job ID (full or short).

        Returns:
            The job.

        Raises:
            JobNotFoundError: If no job matches the given ID.
        """
        with self._lock:
            # Try exact match first
            if job_id in self._jobs:
                return self._jobs[job_id]

            # Try short ID match (first 8 chars)
            for jid, job in self._jobs.items():
                if jid.startswith(job_id):
                    return job

            raise JobNotFoundError(f"Job '{job_id}' not found")

    def cancel_job(self, job_id: str) -> Job:
        """Cancel a pending or queued job.

        Args:
            job_id: The job ID to cancel.

        Returns:
            The cancelled job.

        Raises:
            JobNotFoundError: If no job matches the given ID.
            JobCancellationError: If the job cannot be cancelled (already running/finished).
        """
        job = self.get_job(job_id)

        with self._lock:
            if job.status in (JobStatus.RUNNING,):
                raise JobCancellationError(
                    f"Job {job.short_id} is currently running and cannot be cancelled"
                )
            if job.is_finished:
                raise JobCancellationError(
                    f"Job {job.short_id} is already finished (status={job.status.value})"
                )

            job.status = JobStatus.CANCELLED
            job.completed_at = datetime.now()
            logger.info(f"Job {job.short_id} cancelled")

        return job

    def list_jobs(
        self,
        status_filter: Optional[JobStatus] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[Job]:
        """List jobs with optional filtering.

        Args:
            status_filter: Optional status to filter by.
            limit: Maximum number of jobs to return.
            offset: Number of jobs to skip.

        Returns:
            List of jobs matching the filter, sorted by creation time (newest first).
        """
        with self._lock:
            jobs = list(self._jobs.values())

            if status_filter is not None:
                jobs = [j for j in jobs if j.status == status_filter]

            # Sort by created_at descending (newest first)
            jobs.sort(key=lambda j: j.created_at, reverse=True)

            return jobs[offset : offset + limit]

    def update_job_status(
        self,
        job_id: str,
        status: JobStatus,
        error: Optional[str] = None,
    ) -> Job:
        """Update the status of a job.

        Args:
            job_id: The job ID.
            status: New status.
            error: Optional error message (for FAILED status).

        Returns:
            The updated job.

        Raises:
            JobNotFoundError: If the job is not found.
        """
        job = self.get_job(job_id)

        with self._lock:
            job.status = status
            if status == JobStatus.COMPLETED:
                job.completed_at = datetime.now()
            elif status == JobStatus.FAILED:
                job.completed_at = datetime.now()
                job.error = error
            elif status == JobStatus.RUNNING:
                job.started_at = datetime.now()

        logger.debug(f"Job {job.short_id} status -> {status.value}")
        return job

    @property
    def pending_count(self) -> int:
        """Number of pending/queued jobs."""
        with self._lock:
            return sum(
                1 for j in self._jobs.values() if j.status == JobStatus.QUEUED
            )

    @property
    def running_count(self) -> int:
        """Number of currently running jobs."""
        with self._lock:
            return sum(
                1 for j in self._jobs.values() if j.status == JobStatus.RUNNING
            )

    @property
    def total_count(self) -> int:
        """Total number of jobs (all statuses)."""
        with self._lock:
            return len(self._jobs)

    def clear_finished(self) -> int:
        """Remove all finished jobs from the queue.

        Returns:
            Number of jobs removed.
        """
        with self._lock:
            finished_ids = [
                jid
                for jid, job in self._jobs.items()
                if job.is_finished
            ]
            for jid in finished_ids:
                del self._jobs[jid]

            # Rebuild heap without finished jobs
            self._queue = [
                entry
                for entry in self._queue
                if entry.job_id not in finished_ids
            ]
            heapq.heapify(self._queue)

        logger.info(f"Cleared {len(finished_ids)} finished jobs")
        return len(finished_ids)


@dataclass(order=True)
class _PriorityEntry:
    """Internal entry for the priority queue heap.

    Sorts by priority (ascending), then created_at (ascending),
    then job_id (for stable ordering).
    """

    priority: int
    created_at: datetime
    job_id: str = field(compare=False)
    job: Job = field(compare=False)