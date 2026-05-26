"""
SQLite database manager for AI Studio Local.

Provides CRUD operations for job history, generation metadata,
and system state persistence.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.storage.models import (
    GenerationMetadataRecord,
    JobRecord,
    ModelUsageRecord,
)

logger = logging.getLogger(__name__)


# Current schema version — bump this when making breaking schema changes
SCHEMA_VERSION = 1


class DatabaseError(Exception):
    """Base exception for database errors."""


class DatabaseManager:
    """Manages SQLite database connections and CRUD operations.

    Features:
    - Thread-safe via connection pooling with check_same_thread=False
    - Automatic schema creation and migration
    - Type conversion for JSON fields
    - Prepared statement caching
    """

    def __init__(self, db_path: str) -> None:
        """Initialize the database manager.

        Args:
            db_path: Path to the SQLite database file.
        """
        self._db_path = db_path
        self._local = threading.local()
        self._lock = threading.Lock()

        # Ensure the directory exists
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        # Initialize schema
        self._initialize()

    # ──────────────────────────────────────────
    # Connection management
    # ──────────────────────────────────────────

    def _get_connection(self) -> sqlite3.Connection:
        """Get a thread-local database connection."""
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = sqlite3.connect(
                self._db_path,
                check_same_thread=False,
                detect_types=sqlite3.PARSE_DECLTYPES,
            )
            self._local.conn.row_factory = sqlite3.Row
            self._local.conn.execute("PRAGMA journal_mode=WAL")
            self._local.conn.execute("PRAGMA foreign_keys=ON")
            self._local.conn.execute(f"PRAGMA busy_timeout=5000")
        return self._local.conn

    def close(self) -> None:
        """Close the database connection for the current thread."""
        if hasattr(self._local, "conn") and self._local.conn is not None:
            self._local.conn.close()
            self._local.conn = None

    # ──────────────────────────────────────────
    # Schema management
    # ──────────────────────────────────────────

    def _initialize(self) -> None:
        """Create schema tables if they don't exist."""
        conn = self._get_connection()
        with self._lock:
            cursor = conn.cursor()
            try:
                cursor.executescript(_SCHEMA_SQL)
                conn.commit()
                logger.debug(f"Database initialized at {self._db_path}")
            except sqlite3.Error as e:
                conn.rollback()
                raise DatabaseError(f"Failed to initialize database: {e}") from e

    # ──────────────────────────────────────────
    # Job CRUD
    # ──────────────────────────────────────────

    def save_job(self, job: JobRecord) -> None:
        """Insert or replace a job record.

        Args:
            job: The job record to save.
        """
        conn = self._get_connection()
        with self._lock:
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO jobs (
                        id, status, prompt, model_id, pipeline_type,
                        priority, max_retries, retry_count,
                        negative_prompt, width, height,
                        num_inference_steps, guidance_scale, seed, batch_size,
                        workflow_path, params_json,
                        error, result_images, elapsed_seconds,
                        created_at, started_at, completed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job.id, job.status, job.prompt, job.model_id,
                        job.pipeline_type, job.priority, job.max_retries,
                        job.retry_count, job.negative_prompt, job.width,
                        job.height, job.num_inference_steps, job.guidance_scale,
                        job.seed, job.batch_size, job.workflow_path,
                        job.params_json, job.error, job.result_images,
                        job.elapsed_seconds, job.created_at, job.started_at,
                        job.completed_at,
                    ),
                )
                conn.commit()
            except sqlite3.Error as e:
                conn.rollback()
                raise DatabaseError(f"Failed to save job {job.id}: {e}") from e

    def get_job(self, job_id: str) -> Optional[JobRecord]:
        """Retrieve a job record by ID.

        Args:
            job_id: The job ID.

        Returns:
            JobRecord if found, None otherwise.
        """
        conn = self._get_connection()
        try:
            cursor = conn.execute(
                "SELECT * FROM jobs WHERE id = ?", (job_id,)
            )
            row = cursor.fetchone()
            return self._row_to_job(row) if row else None
        except sqlite3.Error as e:
            raise DatabaseError(f"Failed to get job {job_id}: {e}") from e

    def list_jobs(
        self,
        status: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[JobRecord]:
        """List job records with optional filtering.

        Args:
            status: Optional status filter.
            limit: Maximum records to return.
            offset: Number of records to skip.

        Returns:
            List of JobRecord objects.
        """
        conn = self._get_connection()
        try:
            if status:
                cursor = conn.execute(
                    """SELECT * FROM jobs
                       WHERE status = ?
                       ORDER BY created_at DESC
                       LIMIT ? OFFSET ?""",
                    (status, limit, offset),
                )
            else:
                cursor = conn.execute(
                    """SELECT * FROM jobs
                       ORDER BY created_at DESC
                       LIMIT ? OFFSET ?""",
                    (limit, offset),
                )
            return [self._row_to_job(r) for r in cursor.fetchall()]
        except sqlite3.Error as e:
            raise DatabaseError(f"Failed to list jobs: {e}") from e

    def update_job_status(
        self,
        job_id: str,
        status: str,
        error: Optional[str] = None,
        result_images: Optional[str] = None,
        elapsed_seconds: Optional[float] = None,
    ) -> None:
        """Update the status and optional result fields of a job.

        Args:
            job_id: The job ID.
            status: New status value.
            error: Optional error message.
            result_images: Optional JSON list of output image paths.
            elapsed_seconds: Optional elapsed time.
        """
        conn = self._get_connection()
        now = datetime.now().isoformat()
        with self._lock:
            try:
                completed_fields = ""
                if status in ("completed", "failed", "cancelled"):
                    completed_fields = ", completed_at = ?"

                conn.execute(
                    f"""UPDATE jobs
                        SET status = ?, error = ?, result_images = ?,
                            elapsed_seconds = ?{completed_fields}
                        WHERE id = ?""",
                    (
                        status, error, result_images, elapsed_seconds,
                        *( (now,) if completed_fields else () ),
                        job_id,
                    ),
                )
                conn.commit()
            except sqlite3.Error as e:
                conn.rollback()
                raise DatabaseError(
                    f"Failed to update job {job_id}: {e}"
                ) from e

    def delete_job(self, job_id: str) -> bool:
        """Delete a job record.

        Args:
            job_id: The job ID to delete.

        Returns:
            True if a row was deleted, False otherwise.
        """
        conn = self._get_connection()
        with self._lock:
            try:
                cursor = conn.execute(
                    "DELETE FROM jobs WHERE id = ?", (job_id,)
                )
                conn.commit()
                return cursor.rowcount > 0
            except sqlite3.Error as e:
                conn.rollback()
                raise DatabaseError(
                    f"Failed to delete job {job_id}: {e}"
                ) from e

    def clear_finished_jobs(self) -> int:
        """Delete all finished (completed/failed/cancelled) jobs.

        Returns:
            Number of deleted rows.
        """
        conn = self._get_connection()
        with self._lock:
            try:
                cursor = conn.execute(
                    "DELETE FROM jobs WHERE status IN ('completed', 'failed', 'cancelled')"
                )
                conn.commit()
                return cursor.rowcount
            except sqlite3.Error as e:
                conn.rollback()
                raise DatabaseError(f"Failed to clear finished jobs: {e}") from e

    # ──────────────────────────────────────────
    # Metadata CRUD
    # ──────────────────────────────────────────

    def save_metadata(
        self, metadata: GenerationMetadataRecord
    ) -> int:
        """Save generation metadata.

        Args:
            metadata: The metadata record.

        Returns:
            The auto-generated ID.
        """
        conn = self._get_connection()
        with self._lock:
            try:
                cursor = conn.execute(
                    """INSERT INTO generation_metadata (
                        job_id, prompt, negative_prompt, model_id,
                        pipeline_type, seed, width, height,
                        num_inference_steps, guidance_scale, cfg_scale,
                        batch_size, elapsed_seconds, output_paths, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        metadata.job_id, metadata.prompt,
                        metadata.negative_prompt, metadata.model_id,
                        metadata.pipeline_type, metadata.seed,
                        metadata.width, metadata.height,
                        metadata.num_inference_steps, metadata.guidance_scale,
                        metadata.cfg_scale, metadata.batch_size,
                        metadata.elapsed_seconds, metadata.output_paths,
                        metadata.created_at,
                    ),
                )
                conn.commit()
                return cursor.lastrowid or 0
            except sqlite3.Error as e:
                conn.rollback()
                raise DatabaseError(
                    f"Failed to save metadata: {e}"
                ) from e

    def list_metadata(
        self,
        limit: int = 50,
        offset: int = 0,
    ) -> List[GenerationMetadataRecord]:
        """List generation metadata records.

        Args:
            limit: Maximum records.
            offset: Offset.

        Returns:
            List of metadata records.
        """
        conn = self._get_connection()
        try:
            cursor = conn.execute(
                """SELECT * FROM generation_metadata
                   ORDER BY created_at DESC
                   LIMIT ? OFFSET ?""",
                (limit, offset),
            )
            return [
                GenerationMetadataRecord(**dict(r))
                for r in cursor.fetchall()
            ]
        except sqlite3.Error as e:
            raise DatabaseError(f"Failed to list metadata: {e}") from e

    # ──────────────────────────────────────────
    # Model usage tracking
    # ──────────────────────────────────────────

    def log_model_usage(self, usage: ModelUsageRecord) -> None:
        """Log a model usage event.

        Args:
            usage: The usage record.
        """
        conn = self._get_connection()
        with self._lock:
            try:
                conn.execute(
                    """INSERT INTO model_usage (
                        model_id, pipeline_type, job_id, used_at, duration_seconds
                    ) VALUES (?, ?, ?, ?, ?)""",
                    (
                        usage.model_id, usage.pipeline_type,
                        usage.job_id, usage.used_at, usage.duration_seconds,
                    ),
                )
                conn.commit()
            except sqlite3.Error as e:
                conn.rollback()
                raise DatabaseError(
                    f"Failed to log model usage: {e}"
                ) from e

    def get_model_usage_stats(
        self, model_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Get model usage statistics.

        Args:
            model_id: Optional model ID filter.

        Returns:
            Dict with usage_count, total_duration, average_duration.
        """
        conn = self._get_connection()
        try:
            if model_id:
                cursor = conn.execute(
                    """SELECT COUNT(*) as usage_count,
                              COALESCE(SUM(duration_seconds), 0) as total_duration,
                              COALESCE(AVG(duration_seconds), 0) as avg_duration
                       FROM model_usage
                       WHERE model_id = ?""",
                    (model_id,),
                )
            else:
                cursor = conn.execute(
                    """SELECT COUNT(*) as usage_count,
                              COALESCE(SUM(duration_seconds), 0) as total_duration,
                              COALESCE(AVG(duration_seconds), 0) as avg_duration
                       FROM model_usage"""
                )
            row = cursor.fetchone()
            return dict(row) if row else {}
        except sqlite3.Error as e:
            raise DatabaseError(f"Failed to get usage stats: {e}") from e

    # ──────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> JobRecord:
        """Convert a SQLite row to a JobRecord."""
        return JobRecord(
            id=row["id"],
            status=row["status"],
            prompt=row["prompt"],
            model_id=row["model_id"],
            pipeline_type=row["pipeline_type"],
            priority=row["priority"],
            max_retries=row["max_retries"],
            retry_count=row["retry_count"],
            negative_prompt=row["negative_prompt"],
            width=row["width"],
            height=row["height"],
            num_inference_steps=row["num_inference_steps"],
            guidance_scale=row["guidance_scale"],
            seed=row["seed"],
            batch_size=row["batch_size"],
            workflow_path=row["workflow_path"],
            params_json=row["params_json"],
            error=row["error"],
            result_images=row["result_images"],
            elapsed_seconds=row["elapsed_seconds"],
            created_at=row["created_at"],
            started_at=row["started_at"],
            completed_at=row["completed_at"],
        )


# ──────────────────────────────────────────────
# Schema SQL
# ──────────────────────────────────────────────

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL DEFAULT 'pending',
    prompt TEXT NOT NULL,
    model_id TEXT NOT NULL,
    pipeline_type TEXT NOT NULL DEFAULT 'txt2img',
    priority INTEGER NOT NULL DEFAULT 5,
    max_retries INTEGER NOT NULL DEFAULT 3,
    retry_count INTEGER NOT NULL DEFAULT 0,
    negative_prompt TEXT,
    width INTEGER NOT NULL DEFAULT 512,
    height INTEGER NOT NULL DEFAULT 512,
    num_inference_steps INTEGER NOT NULL DEFAULT 30,
    guidance_scale REAL NOT NULL DEFAULT 7.0,
    seed INTEGER,
    batch_size INTEGER NOT NULL DEFAULT 1,
    workflow_path TEXT,
    params_json TEXT,
    error TEXT,
    result_images TEXT,
    elapsed_seconds REAL,
    created_at TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
CREATE INDEX IF NOT EXISTS idx_jobs_created_at ON jobs(created_at);
CREATE INDEX IF NOT EXISTS idx_jobs_model_id ON jobs(model_id);

CREATE TABLE IF NOT EXISTS generation_metadata (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    prompt TEXT NOT NULL,
    negative_prompt TEXT,
    model_id TEXT NOT NULL,
    pipeline_type TEXT NOT NULL,
    seed INTEGER,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    num_inference_steps INTEGER NOT NULL,
    guidance_scale REAL NOT NULL,
    cfg_scale REAL NOT NULL,
    batch_size INTEGER NOT NULL,
    elapsed_seconds REAL,
    output_paths TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES jobs(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_metadata_job_id ON generation_metadata(job_id);
CREATE INDEX IF NOT EXISTS idx_metadata_model_id ON generation_metadata(model_id);

CREATE TABLE IF NOT EXISTS model_usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id TEXT NOT NULL,
    pipeline_type TEXT NOT NULL,
    job_id TEXT NOT NULL,
    used_at TEXT NOT NULL,
    duration_seconds REAL,
    FOREIGN KEY (job_id) REFERENCES jobs(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_usage_model_id ON model_usage(model_id);
CREATE INDEX IF NOT EXISTS idx_usage_used_at ON model_usage(used_at);

-- Initialize schema version
INSERT OR IGNORE INTO schema_version (version, applied_at)
VALUES (1, datetime('now'));
"""