import json
from typing import Any, Dict
from core.pipelines.base import GenerationResult


def serialize_workflow(result: GenerationResult) -> Dict[str, Any]:
    """Convert a GenerationResult into a JSON‑serialisable dictionary.

    The output contains the generated images (as placeholders – actual image
    objects are not serialisable, so we store their file paths if available) and
    the accumulated metadata.
    """
    # In a real implementation we would save images to disk and store the paths.
    # For now we represent each image by a simple placeholder string.
    images = []
    for idx, img in enumerate(result.images):
        # If the image object has a ``filename`` attribute use it, otherwise a placeholder.
        img_path = getattr(img, "filename", f"image_{idx}.png")
        images.append(img_path)

    return {
        "images": images,
        "metadata": result.metadata,
        "elapsed_seconds": result.elapsed_seconds,
    }


def deserialize_workflow(data: Dict[str, Any]) -> GenerationResult:
    """Create a :class:`GenerationResult` from a previously serialised dict.

    This is a minimal implementation that only restores metadata and elapsed
    time. Image objects are not reconstructed – callers can reload them from the
    stored paths if needed.
    """
    result = GenerationResult()
    result.metadata = data.get("metadata", {})
    result.elapsed_seconds = data.get("elapsed_seconds", 0.0)
    # Images are represented as file paths; we leave them as strings.
    result.images = data.get("images", [])
    return result
