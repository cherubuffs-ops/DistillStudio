r"""
Prove the teacher model can turn a book chunk into usable Q&A.

Run:  .venv\Scripts\python.exe tools\teacher_test.py
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distillstudio import library as L  # noqa: E402

PROMPT = """You are building a training set from a book.

Read the passage and write {n} question-and-answer pairs about it.

Rules:
- Questions must be answerable ONLY from the passage.
- Answers must be complete sentences, 1-3 sentences long.
- Vary the questions: some factual, some about meaning, some about the writer's point.
- Do not mention "the passage" or "the text". Ask as if quizzing a student.
- If the passage has no useful content, return an empty list.

Passage:
\"\"\"
{text}
\"\"\"

Reply with JSON only, in this exact shape:
{{"pairs": [{{"q": "...", "a": "..."}}]}}"""


def main() -> int:
    from openai import OpenAI

    base = "http://127.0.0.1:1234/v1"
    client = OpenAI(base_url=base, api_key="local", timeout=300)

    models = [m.id for m in client.models.list().data]
    print(f"teacher models: {models}")
    model = models[0]

    chunks = L.library_chunks()
    print(f"library chunks: {len(chunks)}")

    # Pick two chunks from different books.
    by_book: dict[str, list[dict]] = {}
    for c in chunks:
        by_book.setdefault(c["book"], []).append(c)
    picks = [v[len(v) // 2] for k, v in list(by_book.items())[:2]]
    print(f"sampling from: {[c['book'] for c in picks]}\n")

    total_pairs = 0
    for i, chunk in enumerate(picks, 1):
        print(f"--- chunk {i}: {chunk['book']} ({len(chunk['text'])} chars) ---")
        prompt = PROMPT.format(n=4, text=chunk["text"][:1800])
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=3000,
            )
            elapsed = time.perf_counter() - t0
            msg = resp.choices[0].message
            raw = msg.content or ""
            reasoning = getattr(msg, "reasoning_content", None) or ""
            usage = resp.usage
            print(f"  replied in {elapsed:.1f}s | tokens {usage.prompt_tokens}->{usage.completion_tokens}")
            print(f"  content={len(raw)} chars, reasoning={len(reasoning)} chars, finish={resp.choices[0].finish_reason}")
        except Exception as exc:  # noqa: BLE001
            print(f"  ERROR: {type(exc).__name__}: {exc}")
            return 1

        # Parse defensively - models often wrap JSON in prose or fences.
        text = raw.strip()
        if "```" in text:
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end == -1:
            print(f"  NO JSON FOUND. Raw head: {raw[:200]!r}")
            return 1
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            print(f"  BAD JSON: {exc}")
            print(f"  Raw head: {raw[:300]!r}")
            return 1

        pairs = data.get("pairs", [])
        print(f"  {len(pairs)} pairs")
        for p in pairs:
            q, a = p.get("q", ""), p.get("a", "")
            ok = len(q) > 10 and len(a) > 15
            print(f"    [{'ok' if ok else 'WEAK'}] Q: {q[:80]}")
            print(f"           A: {a[:90]}")
            if ok:
                total_pairs += 1
        print()

    print(f"usable pairs: {total_pairs}")
    return 0 if total_pairs >= 4 else 1


if __name__ == "__main__":
    raise SystemExit(main())
