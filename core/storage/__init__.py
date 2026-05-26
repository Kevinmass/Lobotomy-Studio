"""
Storage persistence: SQLite database, output management, and metadata.

Provides:
- OutputManager: save/load generated outputs with metadata sidecars
- DatabaseManager: SQLite CRUD operations for jobs, metadata, model usage
- JobRecord, GenerationMetadataRecord, ModelUsageRecord: data models
"""

from core.storage.db import DatabaseManager, DatabaseError
from core.storage.models import (
    GenerationMetadataRecord,
    JobRecord,
    ModelUsageRecord,
)
from core.storage.output import OutputManager

__all__ = [
    "DatabaseManager",
    "DatabaseError",
    "GenerationMetadataRecord",
    "JobRecord",
    "ModelUsageRecord",
    "OutputManager",
]