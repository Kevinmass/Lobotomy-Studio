"""
Tests for the job scheduler, queue, worker, and retry system.
"""

import json
import time
import threading
import unittest
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

from core.scheduler.job import Job, JobError, JobNotFoundError, JobCancellationError, JobStatus
from core.scheduler.queue import JobQueue
from core.scheduler.retry import RetryPolicy, with_retry
from core.scheduler.worker import WorkerManager
from core.storage.db import DatabaseManager
from core.storage.models import JobRecord


class TestJob(unittest.TestCase):
    """Tests for the Job data model."""

    def test_job_creation_defaults(self):
        """Test basic job creation with default values."""
        job = Job(prompt="test prompt", model_id="sd-turbo")
        self.assertEqual(job.prompt, "test prompt")
        self.assertEqual(job.model_id, "sd-turbo")
        self.assertEqual(job.status, JobStatus.PENDING)
        self.assertEqual(job.priority, 5)
        self.assertEqual(job.width, 512)
        self.assertEqual(job.height, 512)
        self.assertIsNotNone(job.id)
        self.assertIsNone(job.started_at)
        self.assertIsNone(job.completed_at)

    def test_job_creation_custom(self):
        """Test job creation with custom values."""
        job = Job(
            prompt="test",
            model_id="sdxl-turbo",
            pipeline_type="img2img",
            priority=1,
            width=1024,
            height=1024,
            num_inference_steps=50,
            guidance_scale=8.0,
            seed=42,
            batch_size=2,
            max_retries=5,
        )
        self.assertEqual(job.priority, 1)
        self.assertEqual(job.pipeline_type, "img2img")
        self.assertEqual(job.width, 1024)
        self.assertEqual(job.seed, 42)

    def test_job_validation_invalid_priority(self):
        """Test that invalid priority raises ValueError."""
        with self.assertRaises(ValueError):
            Job(prompt="test", model_id="sd-turbo", priority=15)

    def test_job_validation_invalid_max_retries(self):
        """Test that invalid max_retries raises ValueError."""
        with self.assertRaises(ValueError):
            Job(prompt="test", model_id="sd-turbo", max_retries=20)

    def test_job_validation_empty_prompt(self):
        """Test that empty prompt raises ValueError."""
        with self.assertRaises(ValueError):
            Job(prompt="", model_id="sd-turbo")

    def test_job_validation_invalid_dimensions(self):
        """Test that invalid dimensions raise ValueError."""
        with self.assertRaises(ValueError):
            Job(prompt="test", model_id="sd-turbo", width=0)

    def test_job_is_finished(self):
        """Test is_finished property for various statuses."""
        for status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
            job = Job(prompt="test", model_id="sd-turbo", status=status)
            self.assertTrue(job.is_finished)

        for status in (JobStatus.PENDING, JobStatus.QUEUED, JobStatus.RUNNING):
            job = Job(prompt="test", model_id="sd-turbo", status=status)
            self.assertFalse(job.is_finished)

    def test_job_elapsed_seconds(self):
        """Test elapsed_seconds property."""
        job = Job(prompt="test", model_id="sd-turbo")
        self.assertIsNone(job.elapsed_seconds)

        now = datetime.now()
        job.started_at = now - timedelta(seconds=5)
        job.completed_at = now
        self.assertAlmostEqual(job.elapsed_seconds, 5.0, delta=0.1)

    def test_job_short_id(self):
        """Test short_id property."""
        job = Job(prompt="test", model_id="sd-turbo")
        self.assertEqual(len(job.short_id), 8)
        self.assertEqual(job.short_id, job.id[:8])


class TestRetryPolicy(unittest.TestCase):
    """Tests for the RetryPolicy."""

    def test_default_policy(self):
        """Test default retry policy values."""
        policy = RetryPolicy()
        self.assertEqual(policy.max_retries, 3)
        self.assertEqual(policy.base_delay_seconds, 5.0)

    def test_get_delay_exponential(self):
        """Test exponential backoff delay calculation."""
        policy = RetryPolicy(base_delay_seconds=1.0, max_delay_seconds=10.0, jitter_seconds=0)
        self.assertEqual(policy.get_delay(0), 0.0)
        self.assertEqual(policy.get_delay(1), 1.0)
        self.assertEqual(policy.get_delay(2), 2.0)
        self.assertEqual(policy.get_delay(3), 4.0)

    def test_get_delay_capped(self):
        """Test that delay is capped at max_delay."""
        policy = RetryPolicy(base_delay_seconds=10.0, max_delay_seconds=15.0, jitter_seconds=0)
        self.assertEqual(policy.get_delay(3), 15.0)  # 40 would be > 15

    def test_should_retry(self):
        """Test should_retry logic."""
        policy = RetryPolicy(max_retries=2)
        self.assertTrue(policy.should_retry(0, ValueError("test")))
        self.assertTrue(policy.should_retry(1, ValueError("test")))
        self.assertFalse(policy.should_retry(2, ValueError("test")))


class TestJobQueue(unittest.TestCase):
    """Tests for the JobQueue."""

    def setUp(self):
        self.queue = JobQueue(max_size=10)

    def test_enqueue_dequeue(self):
        """Test basic enqueue and dequeue."""
        job = Job(prompt="test", model_id="sd-turbo")
        self.queue.enqueue(job)
        self.assertEqual(self.queue.pending_count, 1)

        dequeued = self.queue.dequeue()
        self.assertIsNotNone(dequeued)
        self.assertEqual(dequeued.id, job.id)
        self.assertEqual(dequeued.status, JobStatus.RUNNING)

    def test_enqueue_priority(self):
        """Test that higher-priority jobs are dequeued first."""
        low = Job(prompt="low", model_id="sd-turbo", priority=10)
        high = Job(prompt="high", model_id="sd-turbo", priority=1)

        self.queue.enqueue(low)
        self.queue.enqueue(high)

        first = self.queue.dequeue()
        second = self.queue.dequeue()

        self.assertEqual(first.id, high.id)
        self.assertEqual(second.id, low.id)

    def test_dequeue_empty(self):
        """Test dequeue on empty queue returns None."""
        result = self.queue.dequeue()
        self.assertIsNone(result)

    def test_get_job(self):
        """Test getting a job by ID."""
        job = Job(prompt="test", model_id="sd-turbo")
        self.queue.enqueue(job)

        retrieved = self.queue.get_job(job.id)
        self.assertEqual(retrieved.id, job.id)

    def test_get_job_short_id(self):
        """Test getting a job by short ID."""
        job = Job(prompt="test", model_id="sd-turbo")
        self.queue.enqueue(job)

        retrieved = self.queue.get_job(job.short_id)
        self.assertEqual(retrieved.id, job.id)

    def test_get_job_not_found(self):
        """Test that getting a non-existent job raises."""
        with self.assertRaises(JobNotFoundError):
            self.queue.get_job("nonexistent")

    def test_cancel_job(self):
        """Test cancelling a queued job."""
        job = Job(prompt="test", model_id="sd-turbo")
        self.queue.enqueue(job)

        cancelled = self.queue.cancel_job(job.id)
        self.assertEqual(cancelled.status, JobStatus.CANCELLED)

        # Dequeue should skip cancelled jobs
        result = self.queue.dequeue()
        self.assertIsNone(result)

    def test_cancel_running_job_raises(self):
        """Test that cancelling a running job raises."""
        job = Job(prompt="test", model_id="sd-turbo")
        self.queue.enqueue(job)
        self.queue.dequeue()  # Now RUNNING

        with self.assertRaises(JobCancellationError):
            self.queue.cancel_job(job.id)

    def test_list_jobs(self):
        """Test listing jobs with filters."""
        j1 = Job(prompt="test1", model_id="sd-turbo")
        j2 = Job(prompt="test2", model_id="sd-turbo")
        j3 = Job(prompt="test3", model_id="sd-turbo")

        self.queue.enqueue(j1)
        self.queue.enqueue(j2)
        self.queue.enqueue(j3)

        # All jobs
        all_jobs = self.queue.list_jobs()
        self.assertEqual(len(all_jobs), 3)

        # Filter by status
        queued = self.queue.list_jobs(status_filter=JobStatus.QUEUED)
        self.assertEqual(len(queued), 3)

        running = self.queue.list_jobs(status_filter=JobStatus.RUNNING)
        self.assertEqual(len(running), 0)

    def test_queue_full(self):
        """Test that queue raises when full."""
        small_queue = JobQueue(max_size=2)
        small_queue.enqueue(Job(prompt="test1", model_id="sd-turbo"))
        small_queue.enqueue(Job(prompt="test2", model_id="sd-turbo"))

        with self.assertRaises(ValueError):
            small_queue.enqueue(Job(prompt="test3", model_id="sd-turbo"))

    def test_clear_finished(self):
        """Test clearing finished jobs."""
        j1 = Job(prompt="test1", model_id="sd-turbo")
        j2 = Job(prompt="test2", model_id="sd-turbo")

        self.queue.enqueue(j1)
        self.queue.enqueue(j2)

        # Mark j1 as completed
        self.queue.update_job_status(j1.id, JobStatus.COMPLETED)

        removed = self.queue.clear_finished()
        self.assertEqual(removed, 1)

        # j2 should still be there
        self.assertEqual(self.queue.total_count, 1)
        self.assertEqual(self.queue.pending_count, 1)

    def test_update_job_status(self):
        """Test updating job status."""
        job = Job(prompt="test", model_id="sd-turbo")
        self.queue.enqueue(job)

        self.queue.update_job_status(job.id, JobStatus.COMPLETED)
        updated = self.queue.get_job(job.id)
        self.assertEqual(updated.status, JobStatus.COMPLETED)
        self.assertIsNotNone(updated.completed_at)


class TestDatabaseManager(unittest.TestCase):
    """Tests for the DatabaseManager using an in-memory SQLite database."""

    def setUp(self):
        # Use a temporary in-memory database
        self.db = DatabaseManager(":memory:")

    def tearDown(self):
        self.db.close()

    def test_save_and_get_job(self):
        """Test saving and retrieving a job record."""
        record = JobRecord(
            id="test-id-1",
            status="queued",
            prompt="test prompt",
            model_id="sd-turbo",
            pipeline_type="txt2img",
            priority=5,
            max_retries=3,
            created_at=datetime.now().isoformat(),
        )
        self.db.save_job(record)

        retrieved = self.db.get_job("test-id-1")
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.id, "test-id-1")
        self.assertEqual(retrieved.prompt, "test prompt")
        self.assertEqual(retrieved.status, "queued")

    def test_update_job_status(self):
        """Test updating job status in database."""
        record = JobRecord(
            id="test-id-2",
            status="queued",
            prompt="test",
            model_id="sd-turbo",
            pipeline_type="txt2img",
            priority=5,
            max_retries=3,
            created_at=datetime.now().isoformat(),
        )
        self.db.save_job(record)

        self.db.update_job_status(
            "test-id-2",
            status="completed",
            result_images='["output.png"]',
            elapsed_seconds=1.5,
        )

        updated = self.db.get_job("test-id-2")
        self.assertEqual(updated.status, "completed")
        self.assertEqual(updated.result_images, '["output.png"]')
        self.assertAlmostEqual(updated.elapsed_seconds, 1.5)

    def test_list_jobs(self):
        """Test listing jobs with filters."""
        for i in range(5):
            record = JobRecord(
                id=f"job-{i}",
                status="completed" if i % 2 == 0 else "failed",
                prompt=f"test {i}",
                model_id="sd-turbo",
                pipeline_type="txt2img",
                priority=5,
                max_retries=3,
                created_at=datetime.now().isoformat(),
            )
            self.db.save_job(record)

        all_jobs = self.db.list_jobs()
        self.assertEqual(len(all_jobs), 5)

        completed = self.db.list_jobs(status="completed")
        self.assertEqual(len(completed), 3)

        failed = self.db.list_jobs(status="failed")
        self.assertEqual(len(failed), 2)

    def test_delete_job(self):
        """Test deleting a job record."""
        record = JobRecord(
            id="delete-me",
            status="completed",
            prompt="test",
            model_id="sd-turbo",
            pipeline_type="txt2img",
            priority=5,
            max_retries=3,
            created_at=datetime.now().isoformat(),
        )
        self.db.save_job(record)
        self.assertIsNotNone(self.db.get_job("delete-me"))

        deleted = self.db.delete_job("delete-me")
        self.assertTrue(deleted)
        self.assertIsNone(self.db.get_job("delete-me"))

    def test_clear_finished_jobs(self):
        """Test clearing finished jobs from database."""
        for i in range(3):
            record = JobRecord(
                id=f"finished-{i}",
                status="completed",
                prompt="test",
                model_id="sd-turbo",
                pipeline_type="txt2img",
                priority=5,
                max_retries=3,
                created_at=datetime.now().isoformat(),
            )
            self.db.save_job(record)

        # Also add an active job
        active = JobRecord(
            id="active-job",
            status="queued",
            prompt="active",
            model_id="sd-turbo",
            pipeline_type="txt2img",
            priority=5,
            max_retries=3,
            created_at=datetime.now().isoformat(),
        )
        self.db.save_job(active)

        cleared = self.db.clear_finished_jobs()
        self.assertEqual(cleared, 3)

        remaining = self.db.list_jobs()
        self.assertEqual(len(remaining), 1)
        self.assertEqual(remaining[0].id, "active-job")


class TestWorkerManager(unittest.TestCase):
    """Tests for the WorkerManager."""

    def test_worker_start_stop(self):
        """Test starting and stopping workers."""
        queue = JobQueue(max_size=10)
        executed_jobs = []

        def executor(job):
            executed_jobs.append(job.id)

        worker = WorkerManager(
            job_queue=queue,
            executor=executor,
            num_workers=1,
            poll_interval=0.1,
        )

        worker.start()
        self.assertTrue(worker.is_running)

        # Enqueue a job
        job = Job(prompt="test", model_id="sd-turbo")
        queue.enqueue(job)

        # Give the worker time to process
        time.sleep(0.3)

        worker.stop(wait=True, timeout=2.0)
        self.assertFalse(worker.is_running)

        # Check that the job was executed
        self.assertIn(job.id, executed_jobs)
        updated = queue.get_job(job.id)
        self.assertEqual(updated.status, JobStatus.COMPLETED)

    def test_worker_retry_on_failure(self):
        """Test that worker retries on failure."""
        queue = JobQueue(max_size=10)
        attempts = []

        # Use a retry policy with very short delays for testing
        from core.scheduler.retry import RetryPolicy
        test_retry = RetryPolicy(
            max_retries=2,
            base_delay_seconds=0.01,
            max_delay_seconds=0.05,
            jitter_seconds=0,
        )

        def executor(job):
            attempts.append(len(attempts))
            if len(attempts) < 2:
                raise RuntimeError("Transient error")

        worker = WorkerManager(
            job_queue=queue,
            executor=executor,
            num_workers=1,
            poll_interval=0.1,
            retry_policy=test_retry,
        )

        worker.start()

        job = Job(prompt="test", model_id="sd-turbo", max_retries=2)
        queue.enqueue(job)

        # Give time for retries
        time.sleep(0.5)

        worker.stop(wait=True, timeout=2.0)

        # Job should have succeeded after retries
        updated = queue.get_job(job.id)
        self.assertEqual(updated.status, JobStatus.COMPLETED)
        self.assertGreater(len(attempts), 1)


if __name__ == "__main__":
    unittest.main()