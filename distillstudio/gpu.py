"""
Live GPU telemetry for the training screen.

Uses pynvml (nvidia-ml-py) which reads the same counters GPU-Z / Task Manager
use. If NVML is unavailable we fall back to torch's allocator so the screen
still shows something rather than dying.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field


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


@dataclass
class VramSplit:
    """
    Who is using the card right now.

    Windows does not report per-process GPU memory to nvidia-smi (it returns
    N/A), so this is measured by attribution instead: the student's share is
    taken from PyTorch's own allocator while it is loaded, the teacher's share
    from LM Studio's own report while it is loaded, and whatever remains is the
    desktop. It is an honest estimate, not a measurement of every byte.
    """

    total_gb: float = 0.0
    device_used_gb: float = 0.0
    student_gb: float = 0.0
    teacher_gb: float = 0.0
    other_gb: float = 0.0
    student_active: bool = False
    teacher_active: bool = False
    source: str = ""
    # A model sitting in LM Studio that this run is NOT using (its teacher is a
    # cloud API). It is real memory, but calling it "the teacher" was a lie: the
    # run never loads it, never talks to it, and it is not why the card is busy.
    idle_lmstudio_gb: float = 0.0
    teacher_is_local: bool | None = None

    def as_dict(self) -> dict:
        return {
            "total_gb": round(self.total_gb, 2),
            "device_used_gb": round(self.device_used_gb, 2),
            "student_gb": round(self.student_gb, 2),
            "teacher_gb": round(self.teacher_gb, 2),
            "other_gb": round(self.other_gb, 2),
            "student_active": self.student_active,
            "teacher_active": self.teacher_active,
            "source": self.source,
            "idle_lmstudio_gb": round(self.idle_lmstudio_gb, 2),
            "teacher_is_local": self.teacher_is_local,
        }


# What each side held the last time it was measured. Kept at module level so
# the server can read it without touching the job object.
LAST_STUDENT_GB = 0.0
LAST_TEACHER_GB = 0.0

# Whether the teacher the run is using lives on this PC. None means "not told
# yet", which keeps the old behaviour of inferring it from LM Studio.
teacher_is_local: bool | None = None


def set_teacher_kind(is_local: bool | None) -> None:
    """Tell the GPU panel whether this run's teacher is local, cloud, or unknown."""
    global teacher_is_local
    teacher_is_local = is_local


def record_student_vram(gb: float) -> None:
    global LAST_STUDENT_GB
    LAST_STUDENT_GB = max(0.0, float(gb))


def clear_student_vram() -> None:
    global LAST_STUDENT_GB
    LAST_STUDENT_GB = 0.0


def record_teacher_vram(gb: float) -> None:
    global LAST_TEACHER_GB
    LAST_TEACHER_GB = max(0.0, float(gb))


def clear_teacher_vram() -> None:
    global LAST_TEACHER_GB
    LAST_TEACHER_GB = 0.0


def _device_used_gb() -> tuple[float, float]:
    """(used, total) for the whole card, from NVML, or torch as a fallback."""
    try:
        import pynvml

        pynvml.nvmlInit()
        info = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0))
        return info.used / (1024**3), info.total / (1024**3)
    except Exception:
        try:
            import torch

            if not torch.cuda.is_available():
                return 0.0, 0.0
            free, total = torch.cuda.mem_get_info()
            return (total - free) / (1024**3), total / (1024**3)
        except Exception:
            return 0.0, 0.0


def vram_split(student_active: bool | None = None, teacher_active: bool | None = None) -> VramSplit:
    """
    Build the current split from the last known per-side figures.

    The two sides take turns, so "not active" does not mean zero: the last
    measured figure is still the best answer for how much that side needs. The
    flags tell the screen whether it is on the card right now, and when they are
    not given they are inferred from what is actually holding memory.

    "teacher" means *this run's* teacher. A cloud run has none, so a model left
    sitting in LM Studio is reported separately as idle rather than counted as
    the teacher the run is using. Before the run says which kind of teacher it
    has (None), the old behaviour is kept.
    """
    used, total = _device_used_gb()
    student = LAST_STUDENT_GB
    teacher = LAST_TEACHER_GB

    if student_active is None:
        student_active = LAST_STUDENT_GB > 0
    if teacher_active is None:
        try:
            from . import models_io

            # Cached: the run screen calls this once a second, and spawning
            # "lms ps" that often queued subprocesses and stalled the screen.
            teacher_active = bool(models_io.loaded_local_models_cached())
        except Exception:
            teacher_active = False

    idle = 0.0
    if teacher_is_local is False:
        # This run's teacher is a cloud API, so it is never on this card. If
        # LM Studio happens to hold a model, that is someone else's session and
        # must not be counted or labelled as this run's teacher.
        try:
            from . import models_io

            idle = models_io.teacher_resident_gb_cached("")
        except Exception:
            idle = 0.0
        teacher = 0.0
        teacher_active = False

    # If the teacher is on the card but this process has not measured it yet
    # (a fresh server), ask LM Studio directly rather than reporting zero.
    if teacher_active and teacher <= 0:
        try:
            from . import models_io

            resident = models_io.teacher_resident_gb_cached("")
            if resident > 0:
                teacher = resident
                record_teacher_vram(resident)
        except Exception:
            pass

    if student + teacher > used:
        # Never report more than the card actually holds.
        scale = used / (student + teacher) if (student + teacher) else 1.0
        student *= scale
        teacher *= scale
    other = max(0.0, used - student - teacher)
    source = "measured by this app" if (student or teacher) else "whole card only"
    return VramSplit(
        total_gb=total,
        device_used_gb=used,
        student_gb=student,
        teacher_gb=teacher,
        other_gb=other,
        student_active=bool(student_active),
        teacher_active=bool(teacher_active),
        source=source,
        idle_lmstudio_gb=idle,
        teacher_is_local=teacher_is_local,
    )


def current_process_gb() -> float:
    """Memory this Python process has allocated on the GPU right now."""
    try:
        import torch

        if not torch.cuda.is_available():
            return 0.0
        return torch.cuda.memory_reserved() / (1024**3)
    except Exception:
        return 0.0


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
