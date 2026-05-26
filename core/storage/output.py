"""
Output Manager for AI Studio Local.

Handles saving generated images/videos with metadata sidecar files.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.config import AppConfig, get_default_config

logger = logging.getLogger(__name__)


class OutputManager:
    """Manages saving and organizing generated outputs.

    Handles:
    - Creating output directories
    - Saving images with unique filenames
    - Writing JSON metadata sidecar files
    - Cleaning up old outputs
    """

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        """Initialize the output manager.

        Args:
            config: Optional AppConfig. Uses default if None.
        """
        self._config = config or get_default_config()
        self._storage_cfg = self._config.storage

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    def save_image(
        self,
        image: Any,
        metadata: Optional[Dict[str, Any]] = None,
        subdir: Optional[str] = None,
        filename: Optional[str] = None,
    ) -> Path:
        """Save a generated image to disk.

        Args:
            image: PIL Image object.
            metadata: Optional metadata dict (saved as JSON sidecar).
            subdir: Optional subdirectory within images dir.
            filename: Optional filename. Auto-generated if not provided.

        Returns:
            Path to the saved image file.
        """
        from PIL import Image

        # Ensure image is PIL Image
        if not isinstance(image, Image.Image):
            if hasattr(image, "pil"):
                image = image.pil
            else:
                image = Image.fromarray(image)

        # Build output path
        output_dir = self._ensure_dir(subdir)
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            prompt_slug = self._slugify(
                (metadata or {}).get("prompt", "output")
            )[:30]
            filename = f"{timestamp}_{prompt_slug}.png"

        output_path = output_dir / filename

        # Save image
        image.save(output_path, "PNG")
        logger.info(f"Saved image: {output_path}")

        # Save metadata sidecar
        if self._storage_cfg.save_metadata_sidecar and metadata:
            self._save_metadata(output_path, metadata)

        return output_path

    def save_images(
        self,
        images: List[Any],
        metadata_list: Optional[List[Dict[str, Any]]] = None,
        subdir: Optional[str] = None,
    ) -> List[Path]:
        """Save multiple images.

        Args:
            images: List of PIL Image objects.
            metadata_list: Optional list of metadata dicts (one per image).
            subdir: Optional subdirectory.

        Returns:
            List of paths to saved images.
        """
        paths: List[Path] = []
        for i, image in enumerate(images):
            meta = metadata_list[i] if metadata_list and i < len(metadata_list) else None
            path = self.save_image(image, metadata=meta, subdir=subdir)
            paths.append(path)
        return paths

    def list_outputs(self, subdir: Optional[str] = None) -> List[Dict[str, Any]]:
        """List all saved outputs in a directory.

        Args:
            subdir: Optional subdirectory within images dir.

        Returns:
            List of dicts with 'path', 'filename', 'metadata' keys.
        """
        target_dir = self._get_subdir(subdir)
        if not target_dir.exists():
            return []

        outputs: List[Dict[str, Any]] = []
        for f in sorted(target_dir.iterdir()):
            if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                meta = self._load_metadata(f)
                outputs.append({
                    "path": str(f),
                    "filename": f.name,
                    "metadata": meta,
                    "size_bytes": f.stat().st_size,
                    "modified": datetime.fromtimestamp(f.stat().st_mtime).isoformat(),
                })
        return outputs

    def get_output_dir(self, subdir: Optional[str] = None) -> Path:
        """Get the resolved output directory path.

        Args:
            subdir: Optional subdirectory.

        Returns:
            Path to the output directory.
        """
        return self._ensure_dir(subdir)

    # ──────────────────────────────────────────
    # Internal
    # ──────────────────────────────────────────

    def _ensure_dir(self, subdir: Optional[str] = None) -> Path:
        """Ensure an output directory exists and return its path."""
        base = Path(self._storage_cfg.images_dir)
        if subdir:
            base = base / subdir
        base.mkdir(parents=True, exist_ok=True)
        return base

    def _get_subdir(self, subdir: Optional[str] = None) -> Path:
        """Get output directory path without creating it."""
        base = Path(self._storage_cfg.images_dir)
        if subdir:
            base = base / subdir
        return base

    def _save_metadata(self, image_path: Path, metadata: Dict[str, Any]) -> None:
        """Save metadata as a JSON sidecar file next to the image."""
        meta_path = image_path.with_suffix(".json")
        # Add timestamp to metadata
        metadata["saved_at"] = datetime.now().isoformat()
        metadata["filename"] = image_path.name

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, default=str)
        logger.debug(f"Saved metadata: {meta_path}")

    def _load_metadata(self, image_path: Path) -> Optional[Dict[str, Any]]:
        """Load metadata from a JSON sidecar file."""
        meta_path = image_path.with_suffix(".json")
        if meta_path.exists():
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError) as e:
                logger.warning(f"Failed to load metadata for {image_path}: {e}")
        return None

    def _slugify(self, text: str) -> str:
        """Convert text to a safe filename slug."""
        import re

        text = text.lower().strip()
        text = re.sub(r"[^a-z0-9\s-]", "", text)
        text = re.sub(r"[\s-]+", "_", text)
        return text.strip("_")