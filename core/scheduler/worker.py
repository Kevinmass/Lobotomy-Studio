"""
Worker manager for AI Studio Local.

Runs generation jobs in background threads, handling the full lifecycle:
dequeue -> execute -> complete/fail -> persist results.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Dict, Optional

from core.scheduler.job import Job, JobStatus
from core.scheduler.queue import JobQueue
from core.scheduler.retry import RetryPolicy

logger = logging.getLogger(__name__)


class WorkerManager:
    """Manages background workers that process jobs from the queue.

    Workers run in daemon threads and continuously poll the queue
    for new jobs. Each worker processes one job at a time.

    The actual generation logic is provided via an ``executor`` callback,
    keeping this class decoupled from the specific inference implementation.
    """

    def __init__(
        self,
        job_queue: JobQueue,
        executor: Callable[[Job], None],
        num_workers: int = 1,
        poll_interval: float = 1.0,
        retry_policy: Optional[RetryPolicy] = None,
    ) -> None:
        """Initialize the worker manager.

        Args:
            job_queue: The job queue to pull from.
            executor: Callable that runs a generation job.
                      Should update job.status and job.result/error.
            num_workers: Number of concurrent worker threads.
            poll_interval: Seconds between queue polls when empty.
            retry_policy: Optional retry policy.
        """
        self._queue = job_queue
        self._executor = executor
        self._num_workers = num_workers
        self._poll_interval = poll_interval
        self._retry_policy = retry_policy or RetryPolicy()

        self._workers: Dict[int, threading.Thread] = {}
        self._stop_event = threading.Event()
        self._running = False

    # ──────────────────────────────────────────
    # Lifecycle
    # ──────────────────────────────────────────

    def start(self) -> None:
        """Start the worker threads.

        Workers are daemon threads, so they will automatically exit
        when the main process terminates.
        """
        if self._running:
            logger.warning("WorkerManager is already running")
            return

        self._running = True
        self._stop_event.clear()

        for i in range(self._num_workers):
            worker = threading.Thread(
                target=self._worker_loop,
                name=f"worker-{i}",
                daemon=True,
            )
            worker.start()
            self._workers[i] = worker
            logger.info(f"Worker thread 'worker-{i}' started")

    def stop(self, wait: bool = True, timeout: float = 10.0) -> None:
        """Signal all workers to stop.

        Args:
            wait: If True, wait for workers to finish their current job.
            timeout: Maximum seconds to wait for graceful shutdown.
        """
        if not self._running:
            return

        logger.info("Stopping workers...")
        self._stop_event.set()
        self._running = False

        if wait:
            for wid, worker in list(self._workers.items()):
                worker.join(timeout=timeout)
                if worker.is_alive():
                    logger.warning(f"Worker '{worker.name}' did not stop within {timeout}s")
                else:
                    logger.info(f"Worker '{worker.name}' stopped")

        self._workers.clear()

    @property
    def is_running(self) -> bool:
        """Whether the worker manager is currently running."""
        return self._running

    @property
    def active_worker_count(self) -> int:
        """Number of workers currently processing a job."""
        return sum(
            1 for w in self._workers.values() if w.is_alive()
        )

    # ──────────────────────────────────────────
    # Internal
    # ──────────────────────────────────────────

    def _worker_loop(self) -> None:
        """Main worker loop: poll queue, execute jobs, repeat."""
        while not self._stop_event.is_set():
            job = self._queue.dequeue()

            if job is None:
                # Queue is empty — sleep before polling again
                self._stop_event.wait(self._poll_interval)
                continue

            # Process the job
            try:
                self._process_job_with_retry(job)
            except Exception as e:
                logger.exception(f"Unhandled error processing job {job.short_id}: {e}")
                self._queue.update_job_status(
                    job.id, JobStatus.FAILED, error=str(e)
                )

    def _process_job_with_retry(self, job: Job) -> None:
        """Execute a generation job with automatic retries.

        Args:
            job: The job to execute.
        """
        retries_remaining = min(
            job.max_retries,
            self._retry_policy.max_retries,
        )

        for attempt in range(retries_remaining + 1):
            if self._stop_event.is_set():
                logger.info(f"Job {job.short_id} interrupted by shutdown")
                self._queue.update_job_status(
                    job.id, JobStatus.FAILED, error="Worker shutting down"
                )
                return

            try:
                logger.info(
                    f"Processing job {job.short_id} "
                    f"(attempt {attempt + 1}/{retries_remaining + 1})"
                )

                # Execute the actual generation
                self._executor(job)

                # If executor didn't raise, mark as completed
                if job.status == JobStatus.RUNNING:
                    self._queue.update_job_status(job.id, JobStatus.COMPLETED)

                logger.info(f"Job {job.short_id} completed successfully")
                return

            except Exception as e:
                logger.warning(
                    f"Job {job.short_id} failed on attempt {attempt + 1}: {e}"
                )

                if attempt < retries_remaining:
                    delay = self._retry_policy.get_delay(attempt + 1)
                    logger.info(f"Retrying job {job.short_id} in {delay:.1f}s")
                    job.retry_count = attempt + 1
                    job.error = str(e)

                    if self._stop_event.wait(delay):
                        # Stop was requested during sleep
                        self._queue.update_job_status(
                            job.id, JobStatus.FAILED,
                            error="Worker shutting down during retry delay",
                        )
                        return
                else:
                    # All retries exhausted
                    self._queue.update_job_status(
                        job.id, JobStatus.FAILED,
                        error=f"All retries exhausted: {e}",
                    )
                    logger.error(
                        f"Job {job.short_id} failed after {retries_remaining} retries: {e}"
                    )