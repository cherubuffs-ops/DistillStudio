"""
Live GPU telemetry for the training screen.

Uses pynvml (nvidia-ml-py) which reads the same counters GPU-Z / Task Manager
use. If NVML is unavailable we fall back to torch's allocator so the screen
still shows something rather than dying.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass


@dataclass
class GpuSample:
    name: str = "unknown"
    util_pct: float = 0.0
    vram_used_gb: float = 0.0
    vram_total_gb: float = 0.0
    temp_c: float = 0.0
    power_w: float = 0.0
    available: bool = False


class GpuMonitor:
    def __init__(self) -> None:
        self._nvml = None
        self._handle = None
        self._lock = threading.Lock()
        self._name = "unknown"
        self._total_gb = 0.0
        self._init_nvml()

    def _init_nvml(self) -> None:
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self._name = pynvml.nvmlDeviceGetName(self._handle)
            if isinstance(self._name, bytes):
                self._name = self._name.decode()
            mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            self._total_gb = mem.total / (1024**3)
        except Exception:
            self._nvml = None
            self._handle = None

    def sample(self) -> GpuSample:
        if self._nvml is None:
            return self._torch_fallback()
        try:
            with self._lock:
                pynvml = self._nvml
                mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                util = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
                try:
                    temp = pynvml.nvmlDeviceGetTemperature(
                        self._handle, pynvml.NVML_TEMPERATURE_GPU
                    )
                except Exception:
                    temp = 0.0
                try:
                    power = pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0
                except Exception:
                    power = 0.0
                return GpuSample(
                    name=self._name,
                    util_pct=float(util.gpu),
                    vram_used_gb=mem.used / (1024**3),
                    vram_total_gb=mem.total / (1024**3),
                    temp_c=float(temp),
                    power_w=power,
                    available=True,
                )
        except Exception:
            return self._torch_fallback()

    def _torch_fallback(self) -> GpuSample:
        try:
            import torch

            if not torch.cuda.is_available():
                return GpuSample()
            allocated = torch.cuda.memory_allocated() / (1024**3)
            reserved = torch.cuda.memory_reserved() / (1024**3)
            total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            return GpuSample(
                name=torch.cuda.get_device_name(0),
                util_pct=0.0,
                vram_used_gb=max(allocated, reserved),
                vram_total_gb=total,
                available=True,
            )
        except Exception:
            return GpuSample()

    @property
    def name(self) -> str:
        return self._name

    @property
    def total_gb(self) -> float:
        return self._total_gb


class RateMeter:
    """Exponentially smoothed tokens/sec, ignores startup spikes."""

    def __init__(self, alpha: float = 0.35) -> None:
        self.alpha = alpha
        self._rate = 0.0
        self._last = time.perf_counter()

    def update(self, tokens: int) -> float:
        now = time.perf_counter()
        dt = max(now - self._last, 1e-6)
        self._last = now
        instant = tokens / dt
        self._rate = instant if self._rate == 0 else (
            self.alpha * instant + (1 - self.alpha) * self._rate
        )
        return self._rate

    @property
    def rate(self) -> float:
        return self._rate

    def reset(self) -> None:
        self._rate = 0.0
        self._last = time.perf_counter()
