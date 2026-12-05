r"""
DistillStudio GPU gate.

Purpose: prove PyTorch can actually compute on an NVIDIA GPU with CUDA before any
training code is allowed to run. Returns exit code 1 on failure, so setup.bat can
stop rather than leave someone with a CPU-only install that will never train.

Any working NVIDIA card passes. This is not a Blackwell check: a 30-series or
40-series card is fine, and bf16 is reported as a note rather than a failure
because the trainer falls back to fp16. AMD and Intel GPUs are not supported for
training yet, and a machine with no CUDA device fails with that message.

Run:  .venv\Scripts\python.exe tools\gpu_check.py
"""

from __future__ import annotations

import sys
import time


def line(label: str, value: object) -> None:
    print(f"{label:<28} {value}")


def main() -> int:
    import torch

    print("=" * 62)
    print(" DistillStudio - GPU check")
    print("=" * 62)

    line("PyTorch version", torch.__version__)
    line("Compiled CUDA runtime", torch.version.cuda)
    line("Compiled for Windows", sys.platform.startswith("win"))

    cuda_available = torch.cuda.is_available()
    line("CUDA available", cuda_available)

    if not cuda_available:
        print()
        print("FAIL: no NVIDIA GPU with CUDA was found.")
        print()
        print("  DistillStudio needs an NVIDIA GPU to train. AMD and Intel GPUs")
        print("  are not supported for training yet.")
        print()
        print("  If you do have an NVIDIA card, this usually means the CPU-only")
        print("  PyTorch build was installed, or the NVIDIA driver is older than")
        print("  the CUDA runtime.")
        return 1

    device_count = torch.cuda.device_count()
    line("GPU count", device_count)
    if device_count == 0:
        print()
        print("FAIL: no NVIDIA GPU with CUDA was found.")
        print("  DistillStudio needs an NVIDIA GPU to train. AMD and Intel GPUs")
        print("  are not supported for training yet.")
        return 1

    name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    total_gb = props.total_memory / (1024**3)
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"

    line("GPU name", name)
    line("Total VRAM", f"{total_gb:.1f} GB")
    line("Compute capability", arch)

    arch_list = torch.cuda.get_arch_list()
    line("Torch arch list", ", ".join(arch_list))

    kernel_ok = arch in arch_list
    if kernel_ok:
        line("Native kernels for GPU", f"YES ({arch} present)")
    else:
        line("Native kernels for GPU", f"NO ({arch} missing - will be slow/unsupported)")

    bf16_ok = torch.cuda.is_bf16_supported()
    line("bf16 supported", bf16_ok)

    # ---- Real work on the GPU, not just capability flags -------------------
    print()
    print("Running a real matmul on the GPU...")
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:  # noqa: BLE001 - tuning flags are best-effort
        pass

    dtype = torch.bfloat16 if bf16_ok else torch.float16
    size = 4096
    try:
        a = torch.randn(size, size, device="cuda", dtype=dtype)
        b = torch.randn(size, size, device="cuda", dtype=dtype)

        # Warmup: first CUDA kernel launch pays one-time context init cost.
        torch.cuda.synchronize()
        for _ in range(3):
            a @ b
        torch.cuda.synchronize()

        start = time.perf_counter()
        iterations = 20
        for _ in range(iterations):
            a @ b
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        tflops = (2 * size**3 * iterations) / elapsed / 1e12
        line("Matmul dtype", str(dtype).replace("torch.", ""))
        line("Matmul throughput", f"{tflops:.1f} TFLOP/s")
    except Exception as exc:  # noqa: BLE001 - report, don't crash the gate
        print(f"\nFAIL: GPU compute raised an error: {exc}")
        return 1

    allocated = torch.cuda.memory_allocated() / (1024**3)
    reserved = torch.cuda.memory_reserved() / (1024**3)
    line("VRAM allocated", f"{allocated:.2f} GB")
    line("VRAM reserved", f"{reserved:.2f} GB")

    del a, b
    torch.cuda.empty_cache()

    print()
    # Any card that can actually compute passes. Missing native kernels for a
    # brand-new architecture, or no bf16, are reported as notes: the trainer
    # falls back to fp16, so they make a run slower or less stable, not broken.
    if kernel_ok:
        print(f"PASS - CUDA is active on {name} ({arch}).")
    else:
        print(f"PASS - CUDA is active on {name} ({arch}).")
        print(f"  Note: this PyTorch build has no kernels compiled for {arch}, so it")
        print("  is running through a compatibility path. Updating PyTorch to a build")
        print("  for CUDA 12.8 or newer will make training much faster.")
    if bf16_ok:
        print("Training will use bf16 mixed precision on the GPU.")
    else:
        print("Training will use fp16 instead of bf16 on this card, which is slightly")
        print("less stable for LoRA but works.")
    print()
    print("Ready to train.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
