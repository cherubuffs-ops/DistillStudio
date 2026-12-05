r"""
Check the batch-size estimate against a real measurement.

Run:  .venv\Scripts\python.exe tools\batch_check.py
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distillstudio import model as M  # noqa: E402


def main() -> int:
    spec = M.resolve_spec("Qwen2.5-1.5B-Instruct")
    print("Loading model...")
    t0 = time.perf_counter()
    model = M.load_base_model(spec, qlora=False)
    print(f"Loaded in {time.perf_counter() - t0:.1f}s")

    t0 = time.perf_counter()
    batch, gc = M.probe_batch_size(model, M.MAX_SEQ_LEN, log=lambda m: print("  " + m))
    elapsed = time.perf_counter() - t0
    print(f"\nResult: batch={batch} grad_ckpt={gc} in {elapsed:.1f}s")
    print(f"VRAM now: {M.vram_used_gb():.1f} GB")

    if elapsed > 90:
        print("\nSLOW: the probe should finish in well under 90 seconds.")
        return 1
    if batch < 2:
        print("\nWARNING: batch is very small; check the estimate formula.")
        return 1
    print("\nProbe is fast and found a usable batch.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
