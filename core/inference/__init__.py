"""
Inference engine orchestrating model loading and pipeline execution.

Provides:
- InferenceEngine: central coordinator for generation
"""

from core.inference.engine import InferenceEngine

__all__ = [
    "InferenceEngine",
]