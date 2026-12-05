r"""
Diagnose why batch attempts fail: is memory released between attempts?

Run:  .venv\Scripts\python.exe tools\oom_diag.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from distillstudio import model as M  # noqa: E402


def alloc() -> str:
    return (
        f"alloc={torch.cuda.memory_allocated()/1024**3:.2f}GB "
        f"reserved={torch.cuda.memory_reserved()/1024**3:.2f}GB"
    )


def attempt(model, batch: int, seq_len: int) -> float:
    """One isolated attempt. Locals die when this returns."""
    ids = torch.randint(0, 1000, (batch, seq_len), device="cuda", dtype=torch.long)
    out = model(input_ids=ids, labels=ids)
    loss = out.loss.item()
    out.loss.backward()
    model.zero_grad(set_to_none=True)
    return loss


def main() -> int:
    spec = M.resolve_spec("Qwen2.5-1.5B-Instruct")
    print("Loading model...")
    model = M.load_base_model(spec, qlora=False)
    print(f"After load: {alloc()}")

    for batch in (9, 8, 7, 6, 5, 4, 3, 2, 1):
        print(f"  trying batch {batch}... [{alloc()}]")
        # Handle failure outside the except block: a live traceback keeps the
        # failed computation graph (and its VRAM) allocated.
        failed = False
        loss = 0.0
        try:
            loss = attempt(model, batch, M.MAX_SEQ_LEN)
        except torch.cuda.OutOfMemoryError:
            failed = True
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            failed = True

        if failed:
            print("    FAILED (out of memory)")
            import gc

            gc.collect()
            torch.cuda.empty_cache()
            print(f"    after cleanup: {alloc()}")
            continue

        print(f"    OK loss={loss:.2f}  ->  {alloc()}")
        break

    print(f"\nFinal: {alloc()}")
    print(f"NVML used: {M.vram_used_gb():.1f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
