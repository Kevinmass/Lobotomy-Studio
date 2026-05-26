"""
Schema versioning and migration management for AI Studio Local.

Provides:
- Migration tracking via schema_version table
- Automatic migrations on database initialization
- Forward-only migrations (no rollback support for simplicity)
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# Migration registry: maps version number -> (description, SQL)
# New migrations should be appended to this list.
_MIGRATIONS: Dict[int, Tuple[str, str]] = {
    1: (
        "Initial schema: jobs, generation_metadata, model_usage tables",
        """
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

        CREATE TABLE IF NOT EXISTS model_usage (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_id TEXT NOT NULL,
            pipeline_type TEXT NOT NULL,
            job_id TEXT NOT NULL,
            used_at TEXT NOT NULL,
            duration_seconds REAL,
            FOREIGN KEY (job_id) REFERENCES jobs(id) ON DELETE CASCADE
        );
        """,
    ),
}


class MigrationError(Exception):
    """Raised when a migration fails."""


def get_current_version(conn) -> int:
    """Get the current schema version from the database.

    Args:
        conn: SQLite connection.

    Returns:
        Current version number, or 0 if the table doesn't exist.
    """
    try:
        cursor = conn.execute(
            "SELECT MAX(version) FROM schema_version"
        )
        row = cursor.fetchone()
        return row[0] if row[0] is not None else 0
    except Exception:
        return 0


def run_migrations(conn) -> None:
    """Run all pending migrations up to the latest version.

    Args:
        conn: SQLite connection.

    Raises:
        MigrationError: If any migration fails.
    """
    current = get_current_version(conn)
    latest = max(_MIGRATIONS.keys()) if _MIGRATIONS else 0

    if current >= latest:
        logger.debug(f"Database schema is up-to-date (version {current})")
        return

    logger.info(
        f"Running migrations: {current} -> {latest}"
    )

    for version in range(current + 1, latest + 1):
        if version not in _MIGRATIONS:
            raise MigrationError(
                f"Missing migration for version {version}"
            )

        description, sql = _MIGRATIONS[version]
        logger.info(f"  Applying migration v{version}: {description}")

        try:
            conn.executescript(sql)
            conn.execute(
                "INSERT INTO schema_version (version, applied_at) VALUES (?, ?)",
                (version, datetime.now().isoformat()),
            )
            conn.commit()
            logger.info(f"  Migration v{version} applied successfully")
        except Exception as e:
            conn.rollback()
            raise MigrationError(
                f"Migration v{version} failed: {e}"
            ) from e


def list_migrations() -> List[Dict[str, str]]:
    """List all available migrations with descriptions.

    Returns:
        List of dicts with 'version' and 'description' keys.
    """
    return [
        {"version": str(v), "description": desc}
        for v, (desc, _) in sorted(_MIGRATIONS.items())
    ]


def migration_status(conn) -> List[Dict[str, str]]:
    """Get the status of all migrations (applied or pending).

    Args:
        conn: SQLite connection.

    Returns:
        List of dicts with 'version', 'description', 'applied_at' keys.
    """
    applied: Dict[int, str] = {}
    try:
        cursor = conn.execute(
            "SELECT version, applied_at FROM schema_version ORDER BY version"
        )
        for row in cursor.fetchall():
            applied[row["version"]] = row["applied_at"]
    except Exception:
        pass

    statuses = []
    for version, (description, _) in sorted(_MIGRATIONS.items()):
        statuses.append({
            "version": str(version),
            "description": description,
            "applied_at": applied.get(version, "PENDING"),
        })
    return statuses