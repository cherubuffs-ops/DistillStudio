r"""
Prove the Q&A training path works and the batch probe no longer collapses to 1.

Run:  .venv\Scripts\python.exe tools\qa_train_test.py
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distillstudio import data_gen as D  # noqa: E402
from distillstudio import library as L  # noqa: E402
from distillstudio import model as M  # noqa: E402


def main() -> int:
    pairs = D.load_all_pairs()
    print(f"Q&A pairs on disk: {len(pairs)}")
    if len(pairs) < 6:
        print("Need at least 6 pairs. Run tools/qa_build_test.py first.")
        return 1

    spec = M.resolve_spec("Qwen2.5-1.5B-Instruct")

    print("\n=== building dataset ===")
    rows, stats = M.build_qa_dataset(spec, general_fraction=0.30)
    print(f"mode={stats['mode']} library={stats['library']} general={stats['general']} total={stats['rows']}")
    if rows:
        sample = rows[0]["messages"]
        print(f"first row roles: {[m['role'] for m in sample]}")
        print(f"  user: {sample[1]['content'][:90]}")

    print("\n=== probing batch size with real vocab ===")
    M.cap_vram_fraction()
    model = M.load_base_model(spec, qlora=False)
    model = M._attach_lora(model, spec)
    n = 384
    batch, gc = M.probe_batch_size(model, n, log=lambda s: print("  " + s))
    print(f"-> batch={batch} grad_ckpt={gc}")

    if batch <= 1:
        print("\nFAIL: probe still collapsed to batch 1.")
        return 1
    print("\nProbe fixed: batch > 1.")

    del model
    M._clear_vram()

    print("\n=== short real training run (Q&A mode) ===")
    chunks = L.library_chunks()
    job = M.TrainJob()
    job.start(
        spec,
        chunks,
        epochs=1.0,
        lr=1e-4,
        sample_every_s=45,
        raw_text_mode=False,
        general_fraction=0.30,
    )

    while job.running:
        time.sleep(3)

    st = job.state
    print(f"failed={st.failed} steps={st.step}/{st.total_steps} batch={st.batch_size}")
    print(f"loss={st.loss:.4f}")
    for c in st.changes:
        print("  -", c)
    if st.failed:
        print(st.error_trace[-1500:])
        return 1
    print("Q&A training OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
