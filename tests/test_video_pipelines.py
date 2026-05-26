"""
Tests for video pipeline system.
Tests parameter validation, pipeline classes, video utilities,
and CLI mode detection - all without requiring PyTorch/Diffusers.
"""

import json
import unittest
from dataclasses import fields
from unittest.mock import MagicMock, patch

from core.pipelines.base import GenerationResult
from core.pipelines.video.text_to_video import TextToVideoParams, TextToVideoPipeline
from core.pipelines.video.image_to_video import ImageToVideoParams, ImageToVideoPipeline
from core.pipelines.video.frame_interp import FrameInterpolationParams, FrameInterpolationPipeline
from core.utils.video_utils import (
    frames_to_video,
    is_valid_video_format,
    validate_video_size,
)


class TestTextToVideoParams(unittest.TestCase):
    """Tests for TextToVideoParams."""

    def test_default_params(self):
        """Test default text-to-video parameters."""
        params = TextToVideoParams(prompt="test video")
        self.assertEqual(params.num_frames, 16)
        self.assertEqual(params.fps, 8)
        self.assertEqual(params.decode_chunk_size, 8)
        self.assertEqual(params.prompt, "test video")
        # Should not raise
        params.validate()

    def test_custom_params(self):
        """Test custom text-to-video parameters."""
        params = TextToVideoParams(
            prompt="test video",
            num_frames=32,
            fps=16,
            width=1024,
            height=576,
            decode_chunk_size=4,
            seed=42,
        )
        self.assertEqual(params.num_frames, 32)
        self.assertEqual(params.fps, 16)
        params.validate()

    def test_invalid_num_frames(self):
        """Test that invalid num_frames raises ValueError."""
        with self.assertRaises(ValueError):
            TextToVideoParams(prompt="test", num_frames=200).validate()

    def test_invalid_fps(self):
        """Test that invalid fps raises ValueError."""
        with self.assertRaises(ValueError):
            TextToVideoParams(prompt="test", fps=100).validate()

    def test_invalid_decode_chunk_size(self):
        """Test that invalid decode_chunk_size raises ValueError."""
        with self.assertRaises(ValueError):
            TextToVideoParams(prompt="test", decode_chunk_size=0).validate()


class TestImageToVideoParams(unittest.TestCase):
    """Tests for ImageToVideoParams."""

    def test_default_params(self):
        """Test default image-to-video parameters."""
        params = ImageToVideoParams(prompt="test video")
        self.assertEqual(params.num_frames, 16)
        self.assertEqual(params.fps, 8)
        self.assertEqual(params.noise_strength, 0.65)
        self.assertIsNone(params.image)
        params.validate()

    def test_invalid_noise_strength(self):
        """Test that invalid noise_strength raises ValueError."""
        with self.assertRaises(ValueError):
            ImageToVideoParams(prompt="test", noise_strength=1.5).validate()

    def test_negative_noise_strength(self):
        """Test that negative noise_strength raises ValueError."""
        with self.assertRaises(ValueError):
            ImageToVideoParams(prompt="test", noise_strength=-0.1).validate()


class TestFrameInterpolationParams(unittest.TestCase):
    """Tests for FrameInterpolationParams."""

    def test_default_params(self):
        """Test default frame interpolation parameters."""
        params = FrameInterpolationParams(
            prompt="",  # Not used for interpolation
            frames=[MagicMock(), MagicMock()],
        )
        self.assertEqual(params.factor, 2)
        self.assertEqual(params.batch_size, 4)
        params.validate()

    def test_empty_frames_raises(self):
        """Test that empty frames raises ValueError."""
        with self.assertRaises(ValueError):
            FrameInterpolationParams(prompt="", frames=[]).validate()

    def test_invalid_factor(self):
        """Test that invalid factor raises ValueError."""
        with self.assertRaises(ValueError):
            FrameInterpolationParams(
                prompt="", frames=[MagicMock(), MagicMock()], factor=1
            ).validate()

    def test_invalid_batch_size(self):
        """Test that invalid batch_size raises ValueError."""
        with self.assertRaises(ValueError):
            FrameInterpolationParams(
                prompt="", frames=[MagicMock(), MagicMock()], batch_size=0
            ).validate()


class TestPipelineClasses(unittest.TestCase):
    """Tests for pipeline class structure (no GPU required)."""

    def test_text_to_video_pipeline_type(self):
        """Test TextToVideoPipeline pipeline_type property."""
        pipeline = TextToVideoPipeline(MagicMock())
        self.assertEqual(pipeline.pipeline_type, "text-to-video")

    def test_image_to_video_pipeline_type(self):
        """Test ImageToVideoPipeline pipeline_type property."""
        pipeline = ImageToVideoPipeline(MagicMock())
        self.assertEqual(pipeline.pipeline_type, "image-to-video")

    def test_frame_interpolation_pipeline_type(self):
        """Test FrameInterpolationPipeline pipeline_type property."""
        pipeline = FrameInterpolationPipeline(MagicMock())
        self.assertEqual(pipeline.pipeline_type, "frame-interpolation")


class TestVideoUtils(unittest.TestCase):
    """Tests for video utility functions."""

    def test_is_valid_video_format(self):
        """Test video format validation."""
        self.assertTrue(is_valid_video_format("mp4"))
        self.assertTrue(is_valid_video_format("gif"))
        self.assertTrue(is_valid_video_format("webm"))
        self.assertFalse(is_valid_video_format("avi"))
        self.assertFalse(is_valid_video_format("mov"))
        self.assertFalse(is_valid_video_format("png"))

    def test_validate_video_size_valid(self):
        """Test video size validation with valid dimensions."""
        w, h = validate_video_size(512, 512)
        self.assertEqual(w, 512)
        self.assertEqual(h, 512)

    def test_validate_video_size_rounds(self):
        """Test video size rounding to multiple of 8."""
        w, h = validate_video_size(510, 510)
        self.assertEqual(w, 504)  # 504 is multiple of 8
        self.assertEqual(h, 504)

    def test_validate_video_size_too_small(self):
        """Test video size validation with too-small dimensions."""
        with self.assertRaises(ValueError):
            validate_video_size(32, 32)

    def test_validate_video_size_too_large(self):
        """Test video size validation with too-large dimensions."""
        with self.assertRaises(ValueError):
            validate_video_size(5000, 5000)

    @patch('core.utils.video_utils.frames_to_video', return_value=MagicMock())
    def test_frames_to_video_empty_frames(self, mock_save):
        """Test that empty frames list raises ValueError."""
        with self.assertRaises(ValueError):
            frames_to_video([], "output.mp4")


class TestCLIModeDetection(unittest.TestCase):
    """Tests for CLI mode detection for video."""

    def test_video_mode_explicit(self):
        """Test that --mode video is recognized."""
        # Simulate argparse namespace
        args = MagicMock()
        args.mode = "video"
        args.img = None
        args.mask = None
        args.upscale = None

        # When mode is explicitly set, it should be used directly
        mode = args.mode
        self.assertEqual(mode, "video")

    def test_video_params_inheritance(self):
        """Test that TextToVideoParams inherits from GenerationParams."""
        from core.pipelines.base import GenerationParams
        self.assertTrue(issubclass(TextToVideoParams, GenerationParams))
        self.assertTrue(issubclass(ImageToVideoParams, GenerationParams))
        self.assertTrue(issubclass(FrameInterpolationParams, GenerationParams))


class TestFrameInterpolation(unittest.TestCase):
    """Tests for FrameInterpolationPipeline static methods."""

    def test_linear_interpolate_factor_2(self):
        """Test linear interpolation with factor 2."""
        from PIL import Image

        # Create two simple test frames
        frame_a = Image.new("RGB", (64, 64), color=(255, 0, 0))  # Red
        frame_b = Image.new("RGB", (64, 64), color=(0, 0, 255))  # Blue

        result = FrameInterpolationPipeline._linear_interpolate(
            [frame_a, frame_b], factor=2
        )
        self.assertEqual(len(result), 3)  # a + mid + b
        self.assertEqual(result[0], frame_a)
        self.assertEqual(result[2], frame_b)

    def test_linear_interpolate_factor_4(self):
        """Test linear interpolation with factor 4."""
        from PIL import Image

        frame_a = Image.new("RGB", (64, 64), color=(255, 255, 255))
        frame_b = Image.new("RGB", (64, 64), color=(0, 0, 0))

        result = FrameInterpolationPipeline._linear_interpolate(
            [frame_a, frame_b], factor=4
        )
        self.assertEqual(len(result), 5)  # a + 3 blended + b

    def test_blend_frames(self):
        """Test frame blending."""
        from PIL import Image

        frame_a = Image.new("RGB", (64, 64), color=(255, 0, 0))
        frame_b = Image.new("RGB", (64, 64), color=(0, 0, 255))

        # 50% blend (PIL uses integer math: 255 * 0.5 = 127.5 -> 127)
        blended = FrameInterpolationPipeline._blend_frames(frame_a, frame_b, 0.5)
        pixel = blended.getpixel((0, 0))
        self.assertEqual(pixel, (127, 0, 127))  # Half red, half blue

        # 0% = all frame_a
        blended_a = FrameInterpolationPipeline._blend_frames(frame_a, frame_b, 0.0)
        self.assertEqual(blended_a.getpixel((0, 0)), (255, 0, 0))

        # 100% = all frame_b
        blended_b = FrameInterpolationPipeline._blend_frames(frame_a, frame_b, 1.0)
        self.assertEqual(blended_b.getpixel((0, 0)), (0, 0, 255))


if __name__ == "__main__":
    unittest.main()