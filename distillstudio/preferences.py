"""
Best-of-N answers, ranked by the teacher, turned into DPO pairs.

The student and the teacher must not be on the GPU together. Sampling writes
answers to disk and unloads the student before any ranking call.
"""

from __future__ import annotations

import json
from pathlib import Path

from .config import DATA_DIR
from .curriculum import topic_slug
from .data_gen import _extract_json

PREF_DIR = DATA_DIR / "preferences"
PREF_DIR.mkdir(parents=True, exist_ok=True)

RANK_SYSTEM = "You pick the better student answer. You reply with JSON only."


def pref_dir(topic: str) -> Path:
    folder = PREF_DIR / topic_slug(topic)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def rank_prompt(question: str, first: str, second: str) -> str:
    return (
        "Two answers were given to the same question. Pick the better one.\n\n"
        f"Question: {question}\n\n"
        f"Answer A:\n{first[:700]}\n\n"
        f"Answer B:\n{second[:700]}\n\n"
        'Reply with JSON only: {"winner": "A", "reason": "one sentence"}'
    )


def parse_winner(raw: str) -> str | None:
    data = _extract_json(raw)
    if not data:
        return None
    winner = str(data.get("winner") or "").strip().upper()
    if winner in {"A", "B"}:
        return winner
    return None


def load_pairs(topic: str) -> list[dict]:
    path = pref_dir(topic) / "pairs.jsonl"
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def append_pair(topic: str, row: dict) -> None:
    path = pref_dir(topic) / "pairs.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def rank_pair(teacher, question: str, first: str, second: str) -> dict | None:
    """Ask the teacher which answer is better. Returns a DPO row, or None."""
    if not first.strip() or not second.strip() or first.strip() == second.strip():
        return None
    content, finish = teacher.ask(
        rank_prompt(question, first, second),
        max_tokens=180,
        temperature=0.0,
        system=RANK_SYSTEM,
    )
    if not content or finish == "length":
        return None
    winner = parse_winner(content)
    if winner is None:
        return None
    chosen, rejected = (first, second) if winner == "A" else (second, first)
    return {"prompt": question, "chosen": chosen.strip(), "rejected": rejected.strip()}
