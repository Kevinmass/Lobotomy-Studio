"""
Tests for the DeviceManager hardware detection module.

Verifies:
- DeviceManager initialization and dependency checking
- Hardware detection (CPU, RAM, GPU, CUDA, MPS)
- Recommended device/dtype selection
- would_fit_in_vram() logic
- print_hardware_summary() and to_dict()
- Singleton behavior via get_device_manager()
"""

import os
import platform
from typing import Any, Dict, Generator
from unittest.mock import MagicMock, patch

import pytest

from core.utils.hardware import (
    DeviceManager,
    GPUInfo,
    HardwareProfile,
    detect_hardware,
    get_device_manager,
    print_hardware_summary,
)


# ──────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────


@pytest.fixture(autouse=True)
def reset_manager() -> Generator[None, None, None]:
    """Reset the module-level DeviceManager singleton before/after tests."""
    # We need to reach into the module's private global
    import core.utils.hardware as hw_mod

    old_manager = hw_mod._default_manager
    hw_mod._default_manager = None
    yield
    hw_mod._default_manager = old_manager


@pytest.fixture
def mock_nvidia_smi() -> Generator[Dict[str, Any], None, None]:
    """Mock GPU detection: patch is_cuda_available to True + return a GPU."""
    gpu_info = {
        "index": 0,
        "name": "NVIDIA RTX 4090",
        "total_vram_gb": 24.0,
        "free_vram_gb": 18.5,
        "compute_capability": "8.9",
        "cuda_version": "12.1",
    }
    gpus = [
        GPUInfo(
            index=gpu_info["index"],
            name=gpu_info["name"],
            total_vram_gb=gpu_info["total_vram_gb"],
            free_vram_gb=gpu_info["free_vram_gb"],
            compute_capability=gpu_info["compute_capability"],
            cuda_version=gpu_info["cuda_version"],
        )
    ]
    with (
        patch.object(DeviceManager, "is_cuda_available", return_value=True),
        patch.object(DeviceManager, "get_nvidia_smi_info", return_value=gpus),
    ):
        yield gpu_info


@pytest.fixture
def mock_no_gpu() -> Generator[None, None, None]:
    """Mock no GPU available."""
    with (
        patch.object(DeviceManager, "is_cuda_available", return_value=False),
        patch.object(DeviceManager, "get_nvidia_smi_info", return_value=[]),
    ):
        yield


# ──────────────────────────────────────────────
# GPUInfo dataclass
# ──────────────────────────────────────────────


class TestGPUInfo:
    """Test GPUInfo dataclass construction."""

    def test_basic_gpu_info(self) -> None:
        """GPUInfo should store all fields correctly."""
        gpu = GPUInfo(
            index=0,
            name="Test GPU",
            total_vram_gb=16.0,
            free_vram_gb=8.0,
            compute_capability="8.0",
            cuda_version="12.0",
        )
        assert gpu.index == 0
        assert gpu.name == "Test GPU"
        assert gpu.total_vram_gb == 16.0
        assert gpu.free_vram_gb == 8.0
        assert gpu.compute_capability == "8.0"
        assert gpu.cuda_version == "12.0"

    def test_gpu_info_minimal(self) -> None:
        """GPUInfo should work with only required fields."""
        gpu = GPUInfo(index=0, name="Minimal GPU", total_vram_gb=8.0)
        assert gpu.free_vram_gb is None
        assert gpu.compute_capability is None
        assert gpu.cuda_version is None


# ──────────────────────────────────────────────
# HardwareProfile dataclass
# ──────────────────────────────────────────────


class TestHardwareProfile:
    """Test HardwareProfile dataclass properties."""

    def test_no_gpu_has_gpu_false(self) -> None:
        """has_gpu should be False when no GPU available."""
        profile = HardwareProfile()
        assert profile.has_gpu is False

    def test_cuda_has_gpu_true(self) -> None:
        """has_gpu should be True when CUDA is available."""
        profile = HardwareProfile(cuda_available=True)
        assert profile.has_gpu is True

    def test_mps_has_gpu_true(self) -> None:
        """has_gpu should be True when MPS is available."""
        profile = HardwareProfile(mps_available=True)
        assert profile.has_gpu is True

    def test_total_vram_empty(self) -> None:
        """total_gpu_vram_gb should be 0 with no GPUs."""
        profile = HardwareProfile()
        assert profile.total_gpu_vram_gb == 0.0

    def test_total_vram_with_gpus(self) -> None:
        """total_gpu_vram_gb should sum all GPU VRAM."""
        gpus = [
            GPUInfo(index=0, name="GPU1", total_vram_gb=8.0),
            GPUInfo(index=1, name="GPU2", total_vram_gb=16.0),
        ]
        profile = HardwareProfile(gpus=gpus)
        assert profile.total_gpu_vram_gb == 24.0


# ──────────────────────────────────────────────
# DeviceManager initialization
# ──────────────────────────────────────────────


class TestDeviceManagerInit:
    """Test DeviceManager initialization."""

    def test_init_no_force_detect(self) -> None:
        """DeviceManager should not auto-detect by default."""
        dm = DeviceManager()
        assert dm._profile is None  # No auto-detect

    def test_init_force_detect(self) -> None:
        """DeviceManager with force_detect=True should run detection."""
        dm = DeviceManager(force_detect=True)
        profile = dm.profile
        assert isinstance(profile, HardwareProfile)
        assert profile.cpu_cores > 0
        assert isinstance(profile.platform, str)

    def test_detect_method(self) -> None:
        """Calling detect() explicitly should populate the profile."""
        dm = DeviceManager()
        assert dm._profile is None
        profile = dm.detect()
        assert dm._profile is profile
        assert isinstance(profile, HardwareProfile)

    def test_profile_property_lazy_detect(self) -> None:
        """Accessing .profile should auto-detect if not yet done."""
        dm = DeviceManager()
        assert dm._profile is None
        profile = dm.profile  # This triggers lazy detection
        assert profile is dm._profile


# ──────────────────────────────────────────────
# Hardware detection with mocked GPU
# ──────────────────────────────────────────────


class TestDetectionWithGPU:
    """Test hardware detection with a mocked GPU."""

    def test_detect_with_cuda(self, mock_nvidia_smi: Any) -> None:
        """Detection should find CUDA GPU when nvidia-smi returns data."""
        dm = DeviceManager(force_detect=True)
        profile = dm.profile
        assert profile.cuda_available is True
        assert len(profile.gpus) == 1
        assert profile.gpus[0].name == "NVIDIA RTX 4090"

    def test_recommended_device_cuda(self, mock_nvidia_smi: Any) -> None:
        """Recommended device should be 'cuda' with a powerful GPU."""
        dm = DeviceManager(force_detect=True)
        assert dm.recommended_device == "cuda"

    def test_recommended_dtype_bf16(self, mock_nvidia_smi: Any) -> None:
        """Recommended dtype should be 'bf16' for Ampere+ (CC 8.9)."""
        dm = DeviceManager(force_detect=True)
        assert dm.recommended_dtype == "bf16"

    def test_is_cuda_available(self, mock_nvidia_smi: Any) -> None:
        """is_cuda_available() should return True with mocked GPU."""
        dm = DeviceManager()
        assert dm.is_cuda_available() is True

    def test_would_fit_in_vram(self, mock_nvidia_smi: Any) -> None:
        """would_fit_in_vram should return True for models that fit."""
        dm = DeviceManager(force_detect=True)
        fits, warning = dm.would_fit_in_vram(model_vram_gb=8.0)
        assert fits is True
        assert warning is None

    def test_would_not_fit_in_vram(self, mock_nvidia_smi: Any) -> None:
        """would_fit_in_vram should return False for oversized models."""
        dm = DeviceManager(force_detect=True)
        fits, warning = dm.would_fit_in_vram(model_vram_gb=32.0)
        assert fits is not True
        assert warning is not None
        assert "VRAM" in warning


# ──────────────────────────────────────────────
# Hardware detection without GPU
# ──────────────────────────────────────────────


class TestDetectionWithoutGPU:
    """Test hardware detection when no GPU is available."""

    def test_detect_no_gpu(self, mock_no_gpu: Any) -> None:
        """Detection should work without any GPU."""
        dm = DeviceManager(force_detect=True)
        profile = dm.profile
        assert profile.cuda_available is False
        assert len(profile.gpus) == 0

    def test_recommended_device_cpu(self, mock_no_gpu: Any) -> None:
        """Recommended device should be 'cpu' without GPU."""
        dm = DeviceManager(force_detect=True)
        assert dm.recommended_device == "cpu"

    def test_recommended_dtype_fp32(self, mock_no_gpu: Any) -> None:
        """Recommended dtype should be 'fp32' without GPU."""
        dm = DeviceManager(force_detect=True)
        assert dm.recommended_dtype == "fp32"

    def test_is_cuda_available_no_gpu(self, mock_no_gpu: Any) -> None:
        """is_cuda_available() should return False without GPU."""
        dm = DeviceManager()
        assert dm.is_cuda_available() is False

    def test_would_fit_no_gpu(self, mock_no_gpu: Any) -> None:
        """would_fit_in_vram should return False without GPU."""
        dm = DeviceManager(force_detect=True)
        fits, warning = dm.would_fit_in_vram(model_vram_gb=4.0)
        assert fits is False
        assert "No CUDA GPU" in warning


# ──────────────────────────────────────────────
# to_dict method
# ──────────────────────────────────────────────


class TestToDict:
    """Test DeviceManager.to_dict() serialization."""

    def test_to_dict_returns_dict(self) -> None:
        """to_dict() should return a dictionary."""
        dm = DeviceManager(force_detect=True)
        result = dm.to_dict()
        assert isinstance(result, dict)

    def test_to_dict_has_required_keys(self) -> None:
        """to_dict() should contain all expected keys."""
        dm = DeviceManager(force_detect=True)
        result = dm.to_dict()
        assert "platform" in result
        assert "cpu_cores" in result
        assert "cpu_arch" in result
        assert "ram_gb" in result
        assert "cuda_available" in result
        assert "mps_available" in result
        assert "gpus" in result
        assert isinstance(result["gpus"], list)

    def test_to_dict_no_gpu(self, mock_no_gpu: Any) -> None:
        """to_dict() should show cuda_available=False without GPU."""
        dm = DeviceManager(force_detect=True)
        result = dm.to_dict()
        assert result["cuda_available"] is False
        assert result["gpus"] == []
        assert result["recommended_device"] == "cpu"
        assert result["recommended_dtype"] == "fp32"

    def test_to_dict_with_gpu(self, mock_nvidia_smi: Any) -> None:
        """to_dict() should include GPU details."""
        dm = DeviceManager(force_detect=True)
        result = dm.to_dict()
        assert result["cuda_available"] is True
        assert len(result["gpus"]) == 1
        assert result["gpus"][0]["name"] == "NVIDIA RTX 4090"
        assert result["gpus"][0]["total_vram_gb"] == 24.0
        assert result["recommended_device"] == "cuda"


# ──────────────────────────────────────────────
# Singleton behavior
# ──────────────────────────────────────────────


class TestSingleton:
    """Test the module-level get_device_manager() singleton."""

    def test_get_device_manager_returns_instance(self) -> None:
        """get_device_manager() should return a DeviceManager."""
        dm = get_device_manager()
        assert isinstance(dm, DeviceManager)

    def test_get_device_manager_singleton(self) -> None:
        """get_device_manager() should return the same instance."""
        dm1 = get_device_manager()
        dm2 = get_device_manager()
        assert dm1 is dm2

    def test_detect_hardware_returns_profile(self) -> None:
        """detect_hardware() should return a HardwareProfile."""
        profile = detect_hardware()
        assert isinstance(profile, HardwareProfile)


# ──────────────────────────────────────────────
# print_hardware_summary
# ──────────────────────────────────────────────


class TestPrintSummary:
    """Test print_hardware_summary() doesn't crash."""

    def test_print_hardware_summary_runs(self) -> None:
        """print_hardware_summary() should execute without error."""
        # This just verifies it doesn't raise an exception
        print_hardware_summary()

    def test_print_hardware_summary_with_mock(self, mock_nvidia_smi: Any) -> None:
        """print_hardware_summary() should work with mocked GPU."""
        print_hardware_summary()


# ──────────────────────────────────────────────
# Edge cases
# ──────────────────────────────────────────────


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_vram_detection_fallback(self) -> None:
        """DeviceManager should handle nvidia-smi failures gracefully."""
        # Patch subprocess.run to simulate nvidia-smi failure
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = FileNotFoundError("nvidia-smi not found")
            dm = DeviceManager()
            gpus = dm.get_nvidia_smi_info()
            assert gpus == []

    def test_nvcc_not_found(self) -> None:
        """DeviceManager should handle missing nvcc."""
        dm = DeviceManager()
        # _check_dependencies is called in __init__, nvcc missing is fine
        assert dm._cuda_path is None

    def test_ram_detection_windows(self) -> None:
        """RAM detection should work on Windows (can't mock, just ensure no crash)."""
        # We only care that it doesn't crash on any platform
        dm = DeviceManager()
        profile = dm.detect()
        assert isinstance(profile.ram_gb, float)
        assert profile.ram_gb > 0