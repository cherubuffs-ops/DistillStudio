r"""
Generate a small Q&A set from the real library with the local teacher.

Run:  .venv\Scripts\python.exe tools\qa_build_test.py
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


def main() -> int:
    print(f"qa cache: {D.count_cached()} chunks already converted")

    teacher = D.Teacher("http://127.0.0.1:1234/v1", "")
    models = teacher.list_models()
    print(f"models: {models}")
    teacher.model = models[0]

    chunks = L.library_chunks()
    print(f"library: {len(chunks)} chunks")

    # Spread across books so we don't just learn one title.
    by_book: dict[str, list[dict]] = {}
    for c in chunks:
        by_book.setdefault(c["book"], []).append(c)
    picks = []
    for book, items in by_book.items():
        picks.append(items[len(items) // 2])
    print(f"books: {len(picks)}")

    job = D.QAJob()
    t0 = time.perf_counter()
    job.start(picks, teacher, pairs_per_chunk=3, max_chunks=6)

    last = ""
    while job.running:
        st = job.state
        if st.message != last:
            print(f"  {st.message}")
            last = st.message
        time.sleep(2)

    st = job.state
    print(f"\nfinished={st.finished} failed={st.failed} errors={st.errors}")
    print(f"chunks={st.done} pairs={st.pairs} in {time.perf_counter()-t0:.1f}s")
    if st.log:
        print("errors:")
        for line in st.log[:5]:
            print("  ", line)

    pairs = D.load_all_pairs()
    print(f"\ntotal pairs on disk: {len(pairs)}")
    for p in pairs[:6]:
        print(f"  [{p.book[:28]}] Q: {p.question[:70]}")
        print(f"    A: {p.answer[:90]}")

    return 0 if len(pairs) >= 6 else 1


if __name__ == "__main__":
    raise SystemExit(main())
