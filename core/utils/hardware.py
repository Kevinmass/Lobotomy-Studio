"""
Hardware detection and device management for AI Studio Local.

Provides:
- GPU detection (CUDA, MPS)
- VRAM estimation
- Recommended device / dtype selection
- Hardware profiling information

Note: PyTorch is NOT imported at module load time; it is only imported
lazily when needed, so this module can be used without PyTorch installed.
"""

from __future__ import annotations

import importlib
import logging
import os
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from core.utils.constants import (
    CUDA_MINIMUM_VRAM_GB,
    CUDA_RECOMMENDED_VRAM_GB,
    SDXL_MINIMUM_VRAM_GB,
    VIDEO_MINIMUM_VRAM_GB,
)

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Type aliases
# ──────────────────────────────────────────────

DeviceInfo = Dict[str, Any]


# ──────────────────────────────────────────────
# Dataclasses
# ──────────────────────────────────────────────


@dataclass
class GPUInfo:
    """Information about a detected GPU."""

    index: int
    name: str
    total_vram_gb: float
    free_vram_gb: Optional[float] = None
    compute_capability: Optional[str] = None
    cuda_version: Optional[str] = None


@dataclass
class HardwareProfile:
    """Complete hardware detection result."""

    platform: str = field(default_factory=lambda: platform.system().lower())
    cpu_cores: int = field(default_factory=lambda: os.cpu_count() or 1)
    cpu_arch: str = field(default_factory=lambda: platform.machine())
    ram_gb: float = 0.0

    cuda_available: bool = False
    mps_available: bool = False
    cuda_version: Optional[str] = None
    gpus: List[GPUInfo] = field(default_factory=list)

    recommended_device: str = "cpu"
    recommended_dtype: str = "fp32"
    vram_warning: Optional[str] = None

    @property
    def has_gpu(self) -> bool:
        """Check if any GPU is available."""
        return self.cuda_available or self.mps_available

    @property
    def total_gpu_vram_gb(self) -> float:
        """Total VRAM across all detected GPUs."""
        return sum(gpu.total_vram_gb for gpu in self.gpus)


# ──────────────────────────────────────────────
# DeviceManager
# ──────────────────────────────────────────────


class DeviceManager:
    """Detects hardware capabilities and recommends optimal settings.

    This class collects information about the available hardware:
    - CPU cores, architecture, RAM
    - CUDA-capable GPUs (via nvidia-smi or importlib)
    - MPS (Apple Silicon) availability
    - VRAM capacity per GPU

    All detections are done safely — missing dependencies (torch, pynvml)
    do not cause import errors, only degrade detection quality.
    """

    def __init__(self, force_detect: bool = False) -> None:
        """Initialize DeviceManager.

        Args:
            force_detect: If True, re-detect hardware even if cached.
        """
        self._profile: Optional[HardwareProfile] = None
        self._cuda_path: Optional[str] = None
        self._torch_available: bool = False
        self._pynvml_available: bool = False
        self._cuda_available: Optional[bool] = None  # None = not yet checked

        # Check optional dependencies
        self._check_dependencies()

        if force_detect:
            self.detect()

    def detect(self) -> HardwareProfile:
        """Run full hardware detection and return a HardwareProfile.

        Returns:
            A HardwareProfile with all detected information.
        """
        self._profile = self._build_profile()
        return self._profile

    @property
    def profile(self) -> HardwareProfile:
        """Get the detected hardware profile (auto-detect if not yet done).

        Returns:
            HardwareProfile with cached detection results.
        """
        if self._profile is None:
            self.detect()
        return self._profile  # type: ignore[return-value]

    @property
    def recommended_device(self) -> str:
        """Get the recommended compute device string ('cuda', 'mps', or 'cpu')."""
        return self.profile.recommended_device

    @property
    def recommended_dtype(self) -> str:
        """Get the recommended dtype string ('fp16', 'bf16', or 'fp32')."""
        return self.profile.recommended_dtype

    def is_cuda_available(self) -> bool:
        """Check if CUDA is available (lazy check, imports torch if needed).

        Returns:
            True if CUDA-capable GPU is detected.
        """
        if self._cuda_available is not None:
            return self._cuda_available

        if self._torch_available:
            try:
                import torch  # type: ignore[import-untyped]
                self._cuda_available = torch.cuda.is_available()
            except Exception:
                self._cuda_available = False
        else:
            self._cuda_available = self._detect_cuda_via_nvidia_smi()

        return self._cuda_available

    def get_nvidia_smi_info(self) -> List[GPUInfo]:
        """Query NVIDIA GPUs using nvidia-smi.

        Returns:
            List of GPUInfo dicts, empty list if nvidia-smi is unavailable.
        """
        gpus: List[GPUInfo] = []
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.total,memory.free,compute_cap",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if result.returncode != 0:
                return gpus

            for line in result.stdout.strip().split("\n"):
                line = line.strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 3:
                    continue

                try:
                    index = int(parts[0])
                    name = parts[1]
                    total_vram_mb = float(parts[2]) if parts[2] else 0.0
                    free_vram_mb = float(parts[3]) if len(parts) > 3 and parts[3] else None
                    compute_cap = parts[4] if len(parts) > 4 and parts[4] else None

                    gpu = GPUInfo(
                        index=index,
                        name=name,
                        total_vram_gb=total_vram_mb / 1024.0,
                        free_vram_gb=(free_vram_mb / 1024.0) if free_vram_mb else None,
                        compute_capability=compute_cap,
                        cuda_version=self._get_cuda_version(),
                    )
                    gpus.append(gpu)
                except (ValueError, IndexError):
                    continue
        except (FileNotFoundError, subprocess.TimeoutExpired, Exception) as e:
            logger.debug(f"nvidia-smi not available: {e}")

        return gpus

    # ──────────────────────────────────────────
    # Private methods
    # ──────────────────────────────────────────

    def _check_dependencies(self) -> None:
        """Check which optional dependencies are available."""
        self._torch_available = importlib.util.find_spec("torch") is not None
        self._pynvml_available = importlib.util.find_spec("pynvml") is not None

        # Also check for CUDA toolkit (nvcc)
        try:
            result = subprocess.run(
                ["nvcc", "--version"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if "release" in result.stdout:
                for line in result.stdout.split("\n"):
                    if "release" in line:
                        self._cuda_path = line.strip()
                        break
        except (FileNotFoundError, subprocess.TimeoutExpired, Exception):
            pass

    def _get_cuda_version(self) -> Optional[str]:
        """Try to extract CUDA version."""
        if self._cuda_path:
            # Parse nvcc output
            for part in self._cuda_path.split(","):
                part = part.strip()
                if part.startswith("release"):
                    return part.split()[-1] if " " in part else part

        # Try via torch
        if self._torch_available:
            try:
                import torch  # type: ignore[import-untyped]
                return torch.version.cuda
            except Exception:
                pass
        return None

    def _detect_cuda_via_nvidia_smi(self) -> bool:
        """Detect CUDA availability via nvidia-smi."""
        gpus = self.get_nvidia_smi_info()
        return len(gpus) > 0

    def _detect_ram_gb(self) -> float:
        """Detect total system RAM in GB."""
        try:
            if platform.system() == "Windows":
                import ctypes

                kernel32 = ctypes.windll.kernel32
                kernel32.GlobalMemoryStatusEx.argtypes = [ctypes.c_void_p]
                kernel32.GlobalMemoryStatusEx.restype = ctypes.c_bool

                class MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                memory_status = MEMORYSTATUSEX()
                memory_status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
                kernel32.GlobalMemoryStatusEx(ctypes.byref(memory_status))
                return memory_status.ullTotalPhys / (1024**3)
            elif platform.system() == "Linux":
                with open("/proc/meminfo", "r") as f:
                    for line in f:
                        if line.startswith("MemTotal:"):
                            kb = int(line.split()[1])
                            return kb / (1024 * 1024)
            elif platform.system() == "Darwin":
                import subprocess

                result = subprocess.run(
                    ["sysctl", "-n", "hw.memsize"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if result.returncode == 0:
                    return int(result.stdout.strip()) / (1024**3)
        except Exception as e:
            logger.debug(f"Could not detect RAM: {e}")

        return 8.0  # Fallback: assume 8 GB

    def _detect_mps(self) -> bool:
        """Detect if MPS (Apple Silicon) is available.

        This requires PyTorch to be installed.
        """
        if not self._torch_available:
            return False
        if platform.system() != "Darwin":
            return False
        try:
            import torch  # type: ignore[import-untyped]
            return torch.backends.mps.is_available()  # type: ignore[no-any-return]
        except Exception:
            return False

    def _build_profile(self) -> HardwareProfile:
        """Build a complete hardware profile."""
        # Detect CUDA GPUs
        cuda_available = self.is_cuda_available()
        gpus = self.get_nvidia_smi_info() if cuda_available else []

        # Detect MPS
        mps_available = self._detect_mps()

        # Detect RAM
        ram_gb = self._detect_ram_gb()

        # Determine recommended device
        recommended_device = "cpu"
        recommended_dtype = "fp32"
        vram_warning: Optional[str] = None

        if cuda_available and gpus:
            total_vram = sum(gpu.total_vram_gb for gpu in gpus)
            recommended_device = "cuda"

            if total_vram < CUDA_MINIMUM_VRAM_GB:
                vram_warning = (
                    f"Low VRAM detected ({total_vram:.1f} GB). "
                    f"SD models may be slow. Consider using CPU offloading."
                )
                recommended_dtype = "fp32"
            elif total_vram < 4.0:
                recommended_dtype = "fp16"
            else:
                recommended_dtype = "fp16"

        elif mps_available:
            recommended_device = "mps"
            recommended_dtype = "fp32"  # MPS has limited fp16 support

        # Check if we should recommend bf16 (Ampere+ GPUs)
        if cuda_available and gpus:
            for gpu in gpus:
                if gpu.compute_capability:
                    # Ampere = 8.0, Ada Lovelace = 8.9, Hopper = 9.0
                    major = float(gpu.compute_capability.split(".")[0])
                    if major >= 8.0:
                        recommended_dtype = "bf16"
                        break

        return HardwareProfile(
            platform=platform.system().lower(),
            cpu_cores=os.cpu_count() or 1,
            cpu_arch=platform.machine(),
            ram_gb=ram_gb,
            cuda_available=cuda_available,
            mps_available=mps_available,
            cuda_version=self._get_cuda_version(),
            gpus=gpus,
            recommended_device=recommended_device,
            recommended_dtype=recommended_dtype,
            vram_warning=vram_warning,
        )

    def to_dict(self) -> DeviceInfo:
        """Convert the hardware profile to a serializable dict.

        Returns:
            A dictionary with all hardware info (JSON-compatible).
        """
        p = self.profile
        return {
            "platform": p.platform,
            "cpu_cores": p.cpu_cores,
            "cpu_arch": p.cpu_arch,
            "ram_gb": round(p.ram_gb, 1),
            "cuda_available": p.cuda_available,
            "mps_available": p.mps_available,
            "cuda_version": p.cuda_version,
            "gpus": [
                {
                    "index": gpu.index,
                    "name": gpu.name,
                    "total_vram_gb": round(gpu.total_vram_gb, 2),
                    "free_vram_gb": round(gpu.free_vram_gb, 2) if gpu.free_vram_gb else None,
                    "compute_capability": gpu.compute_capability,
                }
                for gpu in p.gpus
            ],
            "recommended_device": p.recommended_device,
            "recommended_dtype": p.recommended_dtype,
            "vram_warning": p.vram_warning,
            "torch_available": self._torch_available,
        }

    # ──────────────────────────────────────────
    # Utility helpers
    # ──────────────────────────────────────────

    def would_fit_in_vram(
        self,
        model_vram_gb: float = 4.0,
    ) -> Tuple[bool, Optional[str]]:
        """Check if a model of the given VRAM size would fit.

        Args:
            model_vram_gb: Estimated VRAM usage of the model in GB.

        Returns:
            Tuple of (fits, warning_message).
        """
        p = self.profile
        if not p.cuda_available or not p.gpus:
            return (False, "No CUDA GPU available")

        total_vram = p.total_gpu_vram_gb
        fits = total_vram >= model_vram_gb
        warning = None
        if not fits:
            warning = (
                f"Model requires ~{model_vram_gb:.1f} GB VRAM, "
                f"but only {total_vram:.1f} GB available. "
                f"Consider CPU offloading or a smaller model."
            )
        return (fits, warning)


# Module-level convenience instance
_default_manager: Optional[DeviceManager] = None


def get_device_manager() -> DeviceManager:
    """Get or create the default DeviceManager singleton.

    Returns:
        The default DeviceManager instance.
    """
    global _default_manager
    if _default_manager is None:
        _default_manager = DeviceManager()
    return _default_manager


def detect_hardware() -> HardwareProfile:
    """Quick hardware detection using the default manager.

    Returns:
        A HardwareProfile with detected information.
    """
    return get_device_manager().detect()


def print_hardware_summary() -> None:
    """Print a human-readable summary of detected hardware."""
    p = detect_hardware()
    print(f"Platform:      {p.platform}")
    print(f"CPU:           {p.cpu_cores} cores ({p.cpu_arch})")
    print(f"RAM:           {p.ram_gb:.1f} GB")
    print(f"CUDA:          {'✅' if p.cuda_available else '❌'} {p.cuda_version or ''}")
    print(f"MPS:           {'✅' if p.mps_available else '❌'}")
    print(f"GPUs:          {len(p.gpus)}")
    for gpu in p.gpus:
        print(f"  [{gpu.index}] {gpu.name} — {gpu.total_vram_gb:.1f} GB VRAM"
              f"{f' ({gpu.free_vram_gb:.1f} GB free)' if gpu.free_vram_gb else ''}"
              f"{f' CC {gpu.compute_capability}' if gpu.compute_capability else ''}")
    print(f"Recommended:   device={p.recommended_device}, dtype={p.recommended_dtype}")
    if p.vram_warning:
        print(f"⚠️  {p.vram_warning}")