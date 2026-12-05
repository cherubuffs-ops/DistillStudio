"""
Generate topic questions with the local LM Studio teacher and no books.

Run:  .venv\\Scripts\\python.exe tools\\topic_gen_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distillstudio import data_gen  # noqa: E402
from distillstudio import library as L  # noqa: E402


def main() -> int:
    topic = "medieval history"
    target = 200
    teacher = data_gen.Teacher("http://127.0.0.1:1234/v1", "", "local")
    models = teacher.list_models()
    if not models:
        print("FAIL: LM Studio returned no models.")
        return 1
    teacher = data_gen.Teacher("http://127.0.0.1:1234/v1", models[0], "local")
    books = L.list_books()
    print(f"teacher: {teacher.model}")
    print(f"library books on disk: {len(books)} (not passed in)")
    print(f"reference chunks passed: 0")
    print(f"target: {target} questions on {topic}")
    print()

    def show(message: str) -> None:
        print(message, flush=True)

    result = data_gen.generate_topic_pairs(
        teacher,
        topic,
        target_pairs=target,
        reference_chunks=[],
        on_progress=show,
        pairs_per_call=6,
    )
    pairs = data_gen.load_topic_pairs(topic)
    print()
    print(result.message)
    print(f"elapsed_s: {result.elapsed:.1f}")
    print(f"subtopics: {len(result.subtopics)}")
    print(f"pairs: {len(pairs)}")
    print(f"attempts: {result.attempts}")
    print(f"parse_failures: {result.failures}")
    print(f"parse_failure_rate: {result.failure_rate:.1%}")
    print()
    print("--- 5 samples ---")
    for pair in pairs[:5]:
        print(f"Q: {pair.question}")
        print(f"Reasoning: {pair.reasoning}")
        print(f"A: {pair.answer}")
        print()

    ok = len(pairs) >= target and result.failure_rate < 0.05 and not result.stopped
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
