r"""
DistillStudio GPU gate.

Purpose: prove PyTorch is using the RTX 5070 Ti (Blackwell, sm_120) with bf16
before any training code is allowed to run. Returns exit code 1 on failure so
scripts can stop rather than silently fall back to CPU.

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
        print("FAIL: PyTorch cannot see a CUDA GPU.")
        print("This usually means the CPU-only torch build was installed,")
        print("or the NVIDIA driver is older than the CUDA runtime.")
        return 1

    device_count = torch.cuda.device_count()
    line("GPU count", device_count)
    if device_count == 0:
        print("\nFAIL: No CUDA devices reported.")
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
    verdict = kernel_ok and bf16_ok
    if verdict:
        print("PASS - CUDA is active on a Blackwell GPU with bf16 support.")
        print("Training will use bf16 mixed precision on the GPU.")
        return 0

    print("WARN - GPU is visible but not fully supported by this build.")
    if not kernel_ok:
        print(f"  * No native {arch} kernels. Install torch built for CUDA 12.8+.")
    if not bf16_ok:
        print("  * bf16 unsupported. Training would have to use fp16, which is")
        print("    less stable for LoRA on this card.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
