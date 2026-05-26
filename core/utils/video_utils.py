"""
Video utility helpers for AI Studio Local.

Provides:
- Frame-to-video assembly (PNG frames → MP4/GIF)
- Video metadata extraction
- Frame extraction from video files
- Format validation and conversion
"""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

from core.utils.constants import (
    VIDEO_EXTENSIONS,
    SUPPORTED_VIDEO_FORMATS,
)

logger = logging.getLogger(__name__)


def frames_to_video(
    frames: List[Any],
    output_path: Union[str, Path],
    fps: int = 8,
    format: str = "mp4",
) -> Path:
    """Assemble a list of PIL Image frames into a video file.

    Args:
        frames: List of PIL Image frames.
        output_path: Path for the output video file.
        fps: Frames per second.
        format: Output format ('mp4', 'gif', 'webm').

    Returns:
        Path to the saved video file.

    Raises:
        ValueError: If no frames are provided or format is unsupported.
        RuntimeError: If ffmpeg is not available for video formats.
    """
    from PIL import Image

    if not frames:
        raise ValueError("No frames to assemble into video")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert all frames to RGB PIL Images
    pil_frames: List[Image.Image] = []
    for frame in frames:
        if isinstance(frame, Image.Image):
            if frame.mode != "RGB":
                frame = frame.convert("RGB")
            pil_frames.append(frame)
        else:
            pil_frames.append(Image.fromarray(frame).convert("RGB"))

    if format.lower() == "gif":
        # Save as animated GIF
        output_path = output_path.with_suffix(".gif")
        pil_frames[0].save(
            output_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=int(1000 / fps),
            loop=0,
            optimize=True,
        )
        logger.info(f"Saved GIF: {output_path}")
        return output_path

    elif format.lower() in ("mp4", "webm"):
        # Save as video using ffmpeg via imageio or subprocess
        return _save_video_ffmpeg(pil_frames, output_path, fps, format)

    else:
        raise ValueError(
            f"Unsupported video format: {format}. "
            f"Supported: {', '.join(SUPPORTED_VIDEO_FORMATS)}"
        )


def _save_video_ffmpeg(
    frames: List[Any],
    output_path: Path,
    fps: int,
    format: str,
) -> Path:
    """Save frames as a video using ffmpeg.

    Args:
        frames: List of PIL Images.
        output_path: Output path.
        fps: Frames per second.
        format: Video format.

    Returns:
        Path to saved video.
    """
    suffix = f".{format.lower()}"
    output_path = output_path.with_suffix(suffix)

    # Try using imageio first (if available)
    try:
        import imageio

        writer = imageio.get_writer(str(output_path), fps=fps, codec="libx264")
        for frame in frames:
            writer.append_data(frame)
        writer.close()
        logger.info(f"Saved video: {output_path}")
        return output_path
    except ImportError:
        pass

    # Fallback: use ffmpeg via subprocess with temporary PNG files
    with tempfile.TemporaryDirectory() as tmpdir:
        # Save frames as temporary PNG files
        for i, frame in enumerate(frames):
            frame_path = os.path.join(tmpdir, f"frame_{i:06d}.png")
            frame.save(frame_path, "PNG")

        input_pattern = os.path.join(tmpdir, "frame_%06d.png")
        cmd = [
            "ffmpeg",
            "-y",
            "-framerate", str(fps),
            "-i", input_pattern,
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "18",
            str(output_path),
        ]

        try:
            subprocess.run(cmd, capture_output=True, check=True)
            logger.info(f"Saved video: {output_path}")
            return output_path
        except FileNotFoundError:
            raise RuntimeError(
                "ffmpeg is required for video assembly. "
                "Install it via: apt install ffmpeg / brew install ffmpeg / choco install ffmpeg"
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"ffmpeg failed: {e.stderr.decode()}") from e


def extract_frames(
    video_path: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
) -> List[Path]:
    """Extract all frames from a video file as PNG images.

    Args:
        video_path: Path to the video file.
        output_dir: Directory to save frames. If None, uses a temp dir.

    Returns:
        List of paths to extracted frame images.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    if output_dir is None:
        output_dir = Path(tempfile.mkdtemp(prefix="frames_"))
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    output_pattern = str(output_dir / "frame_%06d.png")

    cmd = [
        "ffmpeg",
        "-i", str(video_path),
        "-vf", "fps=8",
        "-frame_pts", "1",
        output_pattern,
    ]

    try:
        subprocess.run(cmd, capture_output=True, check=True)
    except FileNotFoundError:
        raise RuntimeError(
            "ffmpeg is required for frame extraction. "
            "Install it via your package manager."
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg failed: {e.stderr.decode()}") from e

    # Collect extracted frames
    frames = sorted(output_dir.glob("frame_*.png"))
    logger.info(f"Extracted {len(frames)} frames to {output_dir}")
    return frames


def get_video_metadata(video_path: Union[str, Path]) -> dict:
    """Get metadata from a video file using ffprobe.

    Args:
        video_path: Path to the video file.

    Returns:
        Dict with video metadata (duration, fps, width, height, codec).
    """
    import json

    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, check=True)
        data = json.loads(result.stdout)

        metadata = {
            "filename": video_path.name,
            "size_bytes": video_path.stat().st_size,
        }

        if "format" in data:
            metadata.update({
                "duration_seconds": float(data["format"].get("duration", 0)),
                "bit_rate": int(data["format"].get("bit_rate", 0)),
            })

        if "streams" in data:
            for stream in data["streams"]:
                if stream.get("codec_type") == "video":
                    metadata.update({
                        "width": stream.get("width", 0),
                        "height": stream.get("height", 0),
                        "codec": stream.get("codec_name", ""),
                        "fps": eval(stream.get("r_frame_rate", "0/1")),
                    })
                    break

        return metadata

    except FileNotFoundError:
        raise RuntimeError(
            "ffprobe is required for video metadata extraction. "
            "Install ffmpeg via your package manager."
        )
    except (subprocess.CalledProcessError, json.JSONDecodeError) as e:
        raise RuntimeError(f"Failed to get video metadata: {e}") from e


def is_valid_video_format(format: str) -> bool:
    """Check if a format string is a supported video format.

    Args:
        format: Format string (e.g. 'mp4', 'gif', 'webm').

    Returns:
        True if the format is supported.
    """
    return format.lower() in SUPPORTED_VIDEO_FORMATS


def validate_video_size(width: int, height: int) -> Tuple[int, int]:
    """Validate and adjust video dimensions.

    Ensures dimensions are within allowed range and multiples of 8.

    Args:
        width: Video width.
        height: Video height.

    Returns:
        Tuple of (width, height) adjusted to valid values.
    """
    from core.utils.image_utils import round_to_multiple
    from core.utils.constants import MIN_IMAGE_SIZE, MAX_IMAGE_SIZE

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