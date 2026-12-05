r"""
Why did Train not start? Run the real library through the training path and
report exactly what happens.

Run:  .venv\Scripts\python.exe tools\train_diag.py
"""

from __future__ import annotations

import sys
import time
import traceback
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distillstudio import library as L  # noqa: E402
from distillstudio import model as M  # noqa: E402


def main() -> int:
    books = L.list_books()
    chunks = L.library_chunks()
    print(f"library: {len(books)} books, {len(chunks)} chunks")

    spec = M.resolve_spec("Qwen2.5-1.5B-Instruct")
    tok = M.load_tokenizer(spec)
    rows = M.build_sft_dataset(chunks, tok, spec)
    print(f"training rows: {len(rows)}")
    if not rows:
        print("NO ROWS - this is why training cannot start.")
        return 1

    n = M.realistic_seq_len(rows, tok)
    print(f"realistic seq len: {n}")
    lens = []
    for r in rows[:200]:
        try:
            lens.append(len(tok(r["text"], truncation=True, max_length=1024)["input_ids"]))
        except Exception:
            pass
    if lens:
        print(f"sample lengths: min {min(lens)} max {max(lens)}")

    print("\n--- starting a real job (120s cap) ---")
    job = M.TrainJob()
    try:
        job.start(spec, chunks, epochs=1.0, lr=2e-4, sample_every_s=60)
    except Exception:
        print("start() raised:")
        traceback.print_exc()
        return 1

    t0 = time.perf_counter()
    last = ""
    while job.running and time.perf_counter() - t0 < 120:
        st = job.state
        if st.message != last:
            print(f"  [{st.elapsed:5.1f}s] {st.message}")
            last = st.message
        time.sleep(2)

    st = job.state
    print(f"\nrunning={st.running} finished={st.finished} failed={st.failed}")
    print(f"message: {st.message}")
    print(f"step={st.step}/{st.total_steps} batch={st.batch_size}")
    if st.changes:
        for c in st.changes:
            print("  -", c)
    if st.failed:
        print("\nTRACEBACK:")
        print(st.error_trace)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
