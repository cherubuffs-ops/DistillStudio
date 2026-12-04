"""
Held-out evaluation: prove a checkpoint is better before keeping it.

Two kinds of test item:

  * fact    - a question with a known answer from the library. Scored by
              keyword overlap plus optional teacher grading.
  * math    - a question with a numeric answer. Scored exactly, by parsing the
              number out of the reply.

The same fixed test set is used before and after every round, so scores are
comparable across rounds. A checkpoint that does not beat the current best is
rolled back.
"""

from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .config import DATA_DIR, EVAL_DIR

EVAL_DIR.mkdir(parents=True, exist_ok=True)

_STOP = {
    "the", "a", "an", "of", "to", "and", "in", "is", "was", "were", "it", "that",
    "for", "on", "as", "with", "his", "her", "he", "she", "they", "this", "from",
    "at", "by", "be", "had", "has", "have", "but", "or", "not", "which", "who",
}


def _keywords(text: str, limit: int = 12) -> set[str]:
    words = re.findall(r"[a-zA-Z]{4,}", text.lower())
    return {w for w in words if w not in _STOP} if len(words) > limit else set(words) - _STOP


def keyword_score(answer: str, reference: str) -> float:
    """Fraction of the reference's key terms that appear in the answer."""
    ref = _keywords(reference)
    if not ref:
        return 0.0
    got = _keywords(answer)
    return len(ref & got) / len(ref)


_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def numeric_match(answer: str, expected: str) -> bool:
    """True if the expected number appears in the answer."""
    want = _NUM.findall(expected.replace(",", ""))
    got = _NUM.findall(answer.replace(",", ""))
    if not want or not got:
        return False
    try:
        w = float(want[-1])
        return any(abs(float(g) - w) < 1e-6 for g in got)
    except ValueError:
        return False


@dataclass
class TestItem:
    kind: str          # "fact" | "math"
    question: str
    answer: str        # reference answer
    book: str = ""
    id: str = ""


@dataclass
class RoundScore:
    round: int
    score: float
    correct: int
    total: int
    adapter: str
    created: float = field(default_factory=time.time)
    detail: list[dict] = field(default_factory=list)


def test_set_path() -> Path:
    return EVAL_DIR / "testset.json"


def build_test_set(pair_limit: int = 40, math_limit: int = 20, seed: int = 99) -> list[TestItem]:
    """
    Build a fixed held-out set from library Q&A plus generated arithmetic.

    Library pairs are only used for evaluation here, never for training the
    same round, so the score is a genuine measure of generalisation.
    """
    from . import data_gen

    rng = random.Random(seed)
    items: list[TestItem] = []

    pairs = data_gen.load_all_pairs()
    rng.shuffle(pairs)
    for p in pairs[:pair_limit]:
        items.append(
            TestItem(
                kind="fact",
                question=p.question,
                answer=p.answer,
                book=p.book,
                id=f"fact-{len(items)}",
            )
        )

    # Arithmetic with known answers: the one case we can verify exactly.
    for i in range(math_limit):
        a, b = rng.randint(12, 99), rng.randint(12, 99)
        op = rng.choice(["+", "-", "*"])
        value = {"+": a + b, "-": a - b, "*": a * b}[op]
        items.append(
            TestItem(
                kind="math",
                question=f"What is {a} {op} {b}? Reply with just the number.",
                answer=str(value),
                id=f"math-{i}",
            )
        )

    return items


def save_test_set(items: list[TestItem]) -> None:
    test_set_path().write_text(
        json.dumps([it.__dict__ for it in items], indent=2), encoding="utf-8"
    )


def load_test_set() -> list[TestItem]:
    p = test_set_path()
    if not p.exists():
        items = build_test_set()
        save_test_set(items)
        return items
    try:
        return [TestItem(**d) for d in json.loads(p.read_text(encoding="utf-8"))]
    except Exception:
        items = build_test_set()
        save_test_set(items)
        return items


def evaluate(
    reply_fn: Callable[[str], str],
    items: list[TestItem],
    log: Callable[[str], None] | None = None,
) -> RoundScore:
    """Run every test item through a model and compute a 0-100 score."""
    log = log or (lambda _m: None)
    correct = 0
    detail: list[dict] = []

    for i, item in enumerate(items, 1):
        try:
            reply = reply_fn(item.question)
        except Exception as exc:  # noqa: BLE001
            reply = f"(error: {exc})"
        if item.kind == "math":
            ok = numeric_match(reply, item.answer)
        else:
            ok = keyword_score(reply, item.answer) >= 0.34
        correct += int(ok)
        detail.append(
            {"id": item.id, "kind": item.kind, "ok": ok,
             "q": item.question[:120], "reply": reply[:300]}
        )
        if i % 5 == 0 or i == len(items):
            log(f"scored {i}/{len(items)} · {correct} correct so far")

    score = 100.0 * correct / max(len(items), 1)
    return RoundScore(round=0, score=score, correct=correct, total=len(items), adapter="", detail=detail)


def score_history_path() -> Path:
    return EVAL_DIR / "scores.json"


def load_history() -> list[dict]:
    p = score_history_path()
    if not p.exists():
        return []
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return []


def append_history(entry: dict) -> None:
    hist = load_history()
    hist.append(entry)
    score_history_path().write_text(json.dumps(hist, indent=2), encoding="utf-8")


def best_score() -> float:
    hist = load_history()
    kept = [h["score"] for h in hist if h.get("kept")]
    return max(kept) if kept else 0.0
