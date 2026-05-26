"""
Image utility helpers for AI Studio Local.

Provides:
- Image loading, resizing, format conversion
- Grid/batch image assembly
- Validation helpers
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

from core.utils.constants import (
    IMAGE_EXTENSIONS,
    MAX_IMAGE_SIZE,
    MIN_IMAGE_SIZE,
    MULTIPLE_OF,
    SUPPORTED_IMAGE_FORMATS,
)

logger = logging.getLogger(__name__)


def load_image(image_path: Union[str, Path]) -> Any:
    """Load an image from a file path.

    Args:
        image_path: Path to the image file.

    Returns:
        PIL Image object.

    Raises:
        FileNotFoundError: If the file doesn't exist.
        ValueError: If the file format is not supported.
    """
    from PIL import Image

    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError(
            f"Unsupported image format: {path.suffix}. "
            f"Supported: {', '.join(sorted(IMAGE_EXTENSIONS))}"
        )

    image = Image.open(path)
    image.load()  # Ensure full load
    return image


def ensure_rgb(image: Any) -> Any:
    """Ensure an image is in RGB mode.

    Args:
        image: PIL Image.

    Returns:
        PIL Image in RGB mode.
    """
    from PIL import Image

    if image.mode != "RGB":
        return image.convert("RGB")
    return image


def resize_image(
    image: Any,
    width: int,
    height: int,
    resample: Any = None,
) -> Any:
    """Resize an image to the specified dimensions.

    Args:
        image: PIL Image.
        width: Target width (will be rounded to multiple of 8).
        height: Target height (will be rounded to multiple of 8).
        resample: Resampling filter. Defaults to LANCZOS.

    Returns:
        Resized PIL Image.
    """
    from PIL import Image

    width = round_to_multiple(width, MULTIPLE_OF)
    height = round_to_multiple(height, MULTIPLE_OF)

    if resample is None:
        resample = Image.LANCZOS

    return image.resize((width, height), resample)


def round_to_multiple(value: int, multiple: int = MULTIPLE_OF) -> int:
    """Round a value to the nearest multiple.

    Args:
        value: Number to round.
        multiple: Multiple to round to.

    Returns:
        Rounded value.
    """
    return max(64, (value // multiple) * multiple)


def validate_image_size(width: int, height: int) -> Tuple[int, int]:
    """Validate and adjust image dimensions.

    Ensures dimensions are within allowed range and multiples of 8.

    Args:
        width: Image width.
        height: Image height.

    Returns:
        Tuple of (width, height) adjusted to valid values.

    Raises:
        ValueError: If dimensions are outside allowed range.
    """
    if width < MIN_IMAGE_SIZE or width > MAX_IMAGE_SIZE:
        raise ValueError(
            f"Width must be between {MIN_IMAGE_SIZE} and {MAX_IMAGE_SIZE}, got {width}"
        )
    if height < MIN_IMAGE_SIZE or height > MAX_IMAGE_SIZE:
        raise ValueError(
            f"Height must be between {MIN_IMAGE_SIZE} and {MAX_IMAGE_SIZE}, got {height}"
        )

    width = round_to_multiple(width)
    height = round_to_multiple(height)
    return width, height


def make_grid(images: List[Any], rows: int = 1, cols: Optional[int] = None) -> Any:
    """Create a grid of images.

    Args:
        images: List of PIL Images.
        rows: Number of rows.
        cols: Number of columns. Auto-calculated if None.

    Returns:
        PIL Image of the grid.
    """
    from PIL import Image

    if not images:
        raise ValueError("No images to grid")

    if cols is None:
        cols = (len(images) + rows - 1) // rows

    # Get individual image size
    img_width, img_height = images[0].size

    # Create grid canvas
    grid_width = cols * img_width
    grid_height = rows * img_height
    grid = Image.new("RGB", (grid_width, grid_height))

    # Paste images
    for i, img in enumerate(images):
        if i >= rows * cols:
            break
        row = i // cols
        col = i % cols
        grid.paste(ensure_rgb(img), (col * img_width, row * img_height))

    return grid


def image_to_bytes(image: Any, format: str = "PNG") -> bytes:
    """Convert a PIL Image to bytes.

    Args:
        image: PIL Image.
        format: Output format ('PNG', 'JPEG', 'WEBP').

    Returns:
        Image as bytes.
    """
    buf = io.BytesIO()
    image.save(buf, format=format)
    return buf.getvalue()


def is_valid_image_format(format: str) -> bool:
    """Check if a format string is a supported output format.

    Args:
        format: Format string (e.g. 'png', 'jpg').

    Returns:
        True if the format is supported.
    """
    return format.lower() in SUPPORTED_IMAGE_FORMATS