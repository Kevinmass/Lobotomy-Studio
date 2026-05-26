"""
Tests for Sprint 3: img2img, inpainting, and upscaling pipelines.

Verifies:
- Img2ImgPipeline, InpaintingPipeline, UpscalingPipeline initialization
- Img2ImgParams, InpaintingParams, UpscalingParams validation
- InferenceEngine auto-detection of pipeline types
- CLI mode detection from arguments
"""

import pytest

from core.config import PipelineType
from core.inference.engine import InferenceEngine
from core.models.loader import ModelNotInstalledError


# ──────────────────────────────────────────────
# Img2ImgParams validation
# ──────────────────────────────────────────────


class TestImg2ImgParams:
    """Test Img2ImgParams validation."""

    def test_valid_params(self) -> None:
        """Valid img2img params should pass."""
        from core.pipelines.image.img2img import Img2ImgParams

        params = Img2ImgParams(
            prompt="a cat",
            image="fake_image",
            strength=0.75,
        )
        # Validation skips image check in base validate()
        params.validate()

    def test_default_strength(self) -> None:
        """Default strength should be 0.75."""
        from core.pipelines.image.img2img import Img2ImgParams

        params = Img2ImgParams(prompt="test")
        assert params.strength == 0.75


# ──────────────────────────────────────────────
# InpaintingParams validation
# ──────────────────────────────────────────────


class TestInpaintingParams:
    """Test InpaintingParams validation."""

    def test_valid_params(self) -> None:
        """Valid inpainting params should pass."""
        from core.pipelines.image.inpainting import InpaintingParams

        params = InpaintingParams(prompt="fill this")
        params.validate()

    def test_defaults(self) -> None:
        """Default values should be correct."""
        from core.pipelines.image.inpainting import InpaintingParams

        params = InpaintingParams(prompt="test")
        assert params.image is None
        assert params.mask_image is None


# ──────────────────────────────────────────────
# UpscalingParams validation
# ──────────────────────────────────────────────


class TestUpscalingParams:
    """Test UpscalingParams validation."""

    def test_valid_params(self) -> None:
        """Valid upscaling params should pass."""
        from core.pipelines.image.upscaling import UpscalingParams

        params = UpscalingParams(prompt="test", image="fake", scale_factor=2)
        params.validate()

    def test_default_scale(self) -> None:
        """Default scale factor should be 2."""
        from core.pipelines.image.upscaling import UpscalingParams

        params = UpscalingParams(prompt="test", image="fake")
        # Validate will fail due to image being a string, but scale is correct
        assert params.scale_factor == 2


# ──────────────────────────────────────────────
# Pipeline validation (via pipeline classes)
# ──────────────────────────────────────────────


class TestPipelineValidation:
    """Test that pipeline validate_params catches invalid input."""

    def test_img2img_requires_image(self) -> None:
        """Img2ImgPipeline should reject params without image."""
        from core.pipelines.image.img2img import Img2ImgParams, Img2ImgPipeline
        from core.models.loader import ModelLoader

        pipeline = Img2ImgPipeline(ModelLoader())
        params = Img2ImgParams(prompt="test")
        with pytest.raises(ValueError, match="input image is required"):
            pipeline.validate_params(params)

    def test_inpainting_requires_mask(self) -> None:
        """InpaintingPipeline should reject params without mask."""
        from core.pipelines.image.inpainting import InpaintingParams, InpaintingPipeline
        from core.models.loader import ModelLoader

        pipeline = InpaintingPipeline(ModelLoader())
        params = InpaintingParams(prompt="test", image="fake")
        with pytest.raises(ValueError, match="mask image is required"):
            pipeline.validate_params(params)

    def test_upscaling_rejects_bad_scale(self) -> None:
        """UpscalingPipeline should reject invalid scale factor."""
        from core.pipelines.image.upscaling import UpscalingParams, UpscalingPipeline
        from core.models.loader import ModelLoader

        pipeline = UpscalingPipeline(ModelLoader())
        params = UpscalingParams(prompt="test", image="fake", scale_factor=3)
        with pytest.raises(ValueError, match="Scale factor must be 2 or 4"):
            pipeline.validate_params(params)

    def test_upscaling_requires_image(self) -> None:
        """UpscalingPipeline should reject params without image."""
        from core.pipelines.image.upscaling import UpscalingParams, UpscalingPipeline
        from core.models.loader import ModelLoader

        pipeline = UpscalingPipeline(ModelLoader())
        params = UpscalingParams(prompt="test", scale_factor=2)
        with pytest.raises(ValueError, match="input image is required"):
            pipeline.validate_params(params)


# ──────────────────────────────────────────────
# InferenceEngine pipeline registration
# ──────────────────────────────────────────────


class TestInferenceEnginePipelines:
    """Test InferenceEngine registers all 4 pipelines."""

    def test_all_pipelines_registered(self) -> None:
        """All 4 image pipelines should be registered."""
        engine = InferenceEngine()
        pipelines = engine.get_available_pipelines()
        assert len(pipelines) == 4
        assert "txt2img" in pipelines
        assert "img2img" in pipelines
        assert "inpainting" in pipelines
        assert "upscaling" in pipelines

    def test_pipeline_type_detection(self) -> None:
        """Engine._detect_pipeline_type should return correct types."""
        from core.pipelines.base import GenerationParams
        from core.pipelines.image.img2img import Img2ImgParams
        from core.pipelines.image.inpainting import InpaintingParams
        from core.pipelines.image.upscaling import UpscalingParams

        engine = InferenceEngine()

        # txt2img for base params
        result = engine._detect_pipeline_type(GenerationParams(prompt="test"))
        assert result == PipelineType.TXT2IMG.value

        # img2img for Img2ImgParams with image
        result = engine._detect_pipeline_type(
            Img2ImgParams(prompt="test", image="fake")
        )
        assert result == PipelineType.IMG2IMG.value

        # inpainting for InpaintingParams with image + mask
        result = engine._detect_pipeline_type(
            InpaintingParams(prompt="test", image="fake", mask_image="mask")
        )
        assert result == PipelineType.INPAINTING.value

        # upscaling for UpscalingParams with image
        result = engine._detect_pipeline_type(
            UpscalingParams(prompt="test", image="fake", scale_factor=2)
        )
        assert result == PipelineType.UPSCALING.value


# ──────────────────────────────────────────────
# CLI mode detection
# ──────────────────────────────────────────────


class TestCLIModeDetection:
    """Test CLI _detect_mode_from_args function."""

    def test_txt2img_by_default(self) -> None:
        """Default mode should be txt2img."""
        import argparse

        from apps.cli.generate import _detect_mode_from_args

        args = argparse.Namespace(
            prompt="test", img=None, mask=None, upscale=None
        )
        assert _detect_mode_from_args(args) == "txt2img"

    def test_img2img_with_img(self) -> None:
        """--img should imply img2img mode."""
        import argparse

        from apps.cli.generate import _detect_mode_from_args

        args = argparse.Namespace(
            prompt="test", img="input.png", mask=None, upscale=None
        )
        assert _detect_mode_from_args(args) == "img2img"

    def test_inpainting_with_img_and_mask(self) -> None:
        """--img + --mask should imply inpainting mode."""
        import argparse

        from apps.cli.generate import _detect_mode_from_args

        args = argparse.Namespace(
            prompt="test", img="input.png", mask="mask.png", upscale=None
        )
        assert _detect_mode_from_args(args) == "inpainting"

    def test_upscaling_with_img_and_upscale(self) -> None:
        """--img + --upscale should imply upscaling mode."""
        import argparse

        from apps.cli.generate import _detect_mode_from_args

        args = argparse.Namespace(
            prompt="test", img="input.png", mask=None, upscale=2
        )
        assert _detect_mode_from_args(args) == "upscaling"