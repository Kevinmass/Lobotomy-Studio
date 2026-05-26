"""
Dependency injection for the AI Studio Local API.

Provides lazy-initialized singletons for:
- JobQueue, DatabaseManager, WorkerManager
- InferenceEngine
- OutputManager
"""

from __future__ import annotations

import logging
from typing import Optional

from core.config import get_default_config
from core.scheduler import Job, JobQueue, JobStatus, WorkerManager
from core.scheduler.retry import RetryPolicy
from core.storage import DatabaseManager

logger = logging.getLogger(__name__)

# Global state (lazy initialized)
_job_queue: Optional[JobQueue] = None
_db: Optional[DatabaseManager] = None
_worker: Optional[WorkerManager] = None


def get_job_queue() -> JobQueue:
    """Get or create the global job queue singleton."""
    global _job_queue
    if _job_queue is None:
        config = get_default_config()
        retry_policy = RetryPolicy(
            max_retries=config.scheduler.max_retries,
            base_delay_seconds=config.scheduler.retry_delay_seconds,
        )
        _job_queue = JobQueue(
            max_size=config.scheduler.queue_capacity,
            retry_policy=retry_policy,
        )
    return _job_queue


def get_database() -> DatabaseManager:
    """Get or create the global database singleton."""
    global _db
    if _db is None:
        config = get_default_config()
        _db = DatabaseManager(config.storage.db_path)
    return _db


def get_worker_manager() -> WorkerManager:
    """Get or create the global worker manager singleton."""
    global _worker
    if _worker is None:
        from apps.cli.generate import _async_executor

        config = get_default_config()
        retry_policy = RetryPolicy(
            max_retries=config.scheduler.max_retries,
            base_delay_seconds=config.scheduler.retry_delay_seconds,
        )
        _worker = WorkerManager(
            job_queue=get_job_queue(),
            executor=_async_executor,
            num_workers=config.scheduler.max_concurrent_jobs,
            poll_interval=config.scheduler.poll_interval_seconds,
            retry_policy=retry_policy,
        )
        _worker.start()
    return _worker