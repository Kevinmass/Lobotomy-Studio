"""
Data models for database persistence in AI Studio Local.

Defines dataclass-based models that map to SQLite tables
for job history, generation metadata, and system state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional


@dataclass
class JobRecord:
    """Database record for a generation job.

    Maps directly to the 'jobs' table in SQLite.
    """

    id: str
    status: str
    prompt: str
    model_id: str
    pipeline_type: str
    priority: int
    max_retries: int
    retry_count: int = 0
    negative_prompt: Optional[str] = None
    width: int = 512
    height: int = 512
    num_inference_steps: int = 30
    guidance_scale: float = 7.0
    seed: Optional[int] = None
    batch_size: int = 1
    workflow_path: Optional[str] = None
    params_json: Optional[str] = None
    error: Optional[str] = None
    result_images: Optional[str] = None  # JSON list of image paths
    elapsed_seconds: Optional[float] = None
    created_at: str = ""  # ISO format datetime
    started_at: Optional[str] = None
    completed_at: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a dictionary for JSON serialization."""
        result: Dict[str, Any] = {}
        for field_name in self.__dataclass_fields__:
            value = getattr(self, field_name)
            if value is not None or field_name in ("id", "status", "prompt", "model_id"):
                result[field_name] = value
        return result


@dataclass
class GenerationMetadataRecord:
    """Database record for generation metadata.

    Stores detailed metadata about a completed generation,
    linked to the parent job via job_id.
    """

    id: int = 0
    job_id: str = ""
    prompt: str = ""
    negative_prompt: Optional[str] = None
    model_id: str = ""
    pipeline_type: str = ""
    seed: Optional[int] = None
    width: int = 512
    height: int = 512
    num_inference_steps: int = 30
    guidance_scale: float = 7.0
    cfg_scale: float = 7.0
    batch_size: int = 1
    elapsed_seconds: Optional[float] = None
    output_paths: Optional[str] = None  # JSON list
    created_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a dictionary for JSON serialization."""
        result: Dict[str, Any] = {}
        for field_name in self.__dataclass_fields__:
            value = getattr(self, field_name)
            if value is not None:
                result[field_name] = value
        return result


@dataclass
class ModelUsageRecord:
    """Tracks which models have been used and when.

    Useful for usage analytics and cache management.
    """

    id: int = 0
    model_id: str = ""
    pipeline_type: str = ""
    job_id: str = ""
    used_at: str = ""  # ISO datetime
    duration_seconds: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a dictionary for JSON serialization."""
        result: Dict[str, Any] = {}
        for field_name in self.__dataclass_fields__:
            value = getattr(self, field_name)
            if value is not None:
                result[field_name] = value
        return result