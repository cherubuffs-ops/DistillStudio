"""
Real Qwen2.5-3B QLoRA run. Prints loss, RAM, and peak VRAM.

Run:  .venv\\Scripts\\python.exe tools\\qlora_3b_check.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distillstudio import model  # noqa: E402


def snapshot() -> str:
    import psutil
    import torch

    ram = psutil.virtual_memory()
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        used = (total - free) / (1024**3)
        total_gb = total / (1024**3)
    else:
        used, total_gb = 0.0, 0.0
    return (
        f"RAM {ram.used / (1024**3):.1f}/{ram.total / (1024**3):.1f} GB "
        f"VRAM {used:.1f}/{total_gb:.1f} GB"
    )


def main() -> int:
    spec = model.resolve_spec("Qwen2.5-3B-Instruct")
    if not spec.use_qlora:
        print("FAIL: 3B is not marked for QLoRA")
        return 1
    print("start", snapshot(), flush=True)
    ram_start = __import__("psutil").virtual_memory().used
    peak_vram = 0.0
    job = model.TrainJob()
    job.start(
        spec,
        [],
        epochs=0.2,
        lr=1e-4,
        sample_every_s=600,
        raw_text_mode=False,
        topic="medieval history",
    )
    losses = []
    last_message = ""
    while job.running:
        loss = job.state.loss
        if isinstance(loss, float) and loss == loss:
            losses.append(loss)
        text = snapshot()
        try:
            used = float(text.split("VRAM ")[1].split("/")[0])
            peak_vram = max(peak_vram, used)
        except Exception:
            pass
        if job.state.message != last_message:
            print(job.state.message, "|", text, flush=True)
            last_message = job.state.message
        time.sleep(5)
    print("final", job.state.message, flush=True)
    print("loss_first", losses[0] if losses else None, "loss_last", losses[-1] if losses else None, flush=True)
    print(f"peak_vram_gb {peak_vram:.2f}", flush=True)
    ram_end = __import__("psutil").virtual_memory().used
    print(f"ram_delta_gb {(ram_end - ram_start) / (1024**3):.2f}", flush=True)
    if job.state.failed:
        print(job.state.error_trace[-800:])
        print("FAIL")
        return 1
    if len(losses) < 2 or not (losses[-1] < losses[0]):
        print("FAIL: loss did not fall")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
