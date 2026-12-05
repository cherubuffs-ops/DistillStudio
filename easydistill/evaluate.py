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
    kind: str          # "fact" | "math" | "open" | "short" | "general"
    question: str
    answer: str        # reference answer
    book: str = ""
    id: str = ""
    group: str = "topic"       # "topic" or "general"
    method: str = "judge"      # "judge" or "exact"
    reasoning: str = ""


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


# --- Per-topic held-out test ------------------------------------------------
# Built once, before training, and stored apart from the training questions.
# Training refuses any question whose text hash is in this file.

GENERAL_SLICE: list[TestItem] = [
    TestItem(
        kind="general",
        group="general",
        method="exact",
        question="What is 17 + 28? Reply with just the number.",
        answer="45",
        id="general-add",
    ),
    TestItem(
        kind="general",
        group="general",
        method="exact",
        question="What is 12 * 8? Reply with just the number.",
        answer="96",
        id="general-mul",
    ),
    TestItem(
        kind="general",
        group="general",
        method="exact",
        question="What is 90 - 27? Reply with just the number.",
        answer="63",
        id="general-sub",
    ),
    TestItem(
        kind="general",
        group="general",
        method="exact",
        question="Reply with exactly this one word and nothing else: pineapple",
        answer="pineapple",
        id="general-word",
    ),
]

JUDGE_SYSTEM = "You grade one student answer. You reply with JSON only."

JUDGE_PROMPT = """Grade this answer with integers from 0 to 10.
correctness: how factually right it is against the reference.
reasoning: whether the steps actually support the answer.
clarity: whether a reader can follow it.

Question: {q}
Reference answer: {a}
Student answer: {reply}

Reply with JSON only, in exactly this shape:
{{"correctness": 0, "reasoning": 0, "clarity": 0}}"""

HELD_OUT_PROMPT = """Write a quiz that will be hidden from training.

Topic: {topic}
Do not ask any of these questions:
{avoid}

Write {n_open} open questions and {n_short} short questions.
Open questions need a 1-2 sentence reference answer.
Short questions need an answer of at most 6 words (a name, a place, or a year).

Reply with JSON only:
{{"open": [{{"q": "...", "a": "..."}}], "short": [{{"q": "...", "a": "..."}}]}}"""


def topic_eval_dir(topic: str) -> Path:
    from .curriculum import topic_slug

    folder = EVAL_DIR / topic_slug(topic)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def topic_test_path(topic: str) -> Path:
    return topic_eval_dir(topic) / "testset.json"


@dataclass
class ScoreReport:
    topic_score: float
    general_score: float
    topic_n: int
    general_n: int
    detail: list[dict] = field(default_factory=list)


def _clamp_score(value: object) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(10.0, number))


def exact_points(reply: str, expected: str) -> float:
    """10 if the short answer is present, else 0."""
    reply = (reply or "").strip()
    expected = (expected or "").strip()
    if not reply or not expected:
        return 0.0
    if numeric_match(reply, expected) and _NUM.search(expected):
        return 10.0
    if expected.lower() in reply.lower():
        return 10.0
    folded = re.sub(r"[^a-z0-9]+", " ", reply.lower()).strip()
    want = re.sub(r"[^a-z0-9]+", " ", expected.lower()).strip()
    return 10.0 if want and want in folded else 0.0


def judge_points(teacher, item: TestItem, reply: str) -> float:
    """Mean of correctness, reasoning, and clarity, each 0-10."""
    from .data_gen import _extract_json

    prompt = (
        JUDGE_PROMPT.replace("{q}", item.question)
        .replace("{a}", item.answer)
        .replace("{reply}", (reply or "")[:1200])
    )
    # The prompt template uses doubled braces so .replace is safe. The model
    # still sees single braces because this string is not passed through format.
    prompt = prompt.replace("{{", "{").replace("}}", "}")
    last_error = "empty"
    for _ in range(2):
        content, finish = teacher.ask(
            prompt, max_tokens=200, temperature=0.0, system=JUDGE_SYSTEM
        )
        if not content or finish == "length":
            last_error = "truncated" if finish == "length" else "empty"
            continue
        data = _extract_json(content)
        if not data:
            last_error = "unparseable"
            continue
        scores = [
            _clamp_score(data.get("correctness")),
            _clamp_score(data.get("reasoning")),
            _clamp_score(data.get("clarity")),
        ]
        return sum(scores) / 3.0
    return 0.0


def score_answers(items: list[TestItem], replies: list[str], teacher) -> ScoreReport:
    """
    Score prepared answers. The student model must already be unloaded.

    Topic items and the general-ability slice are reported separately.
    Open topic items use the teacher as judge. Short items are exact.
    """
    topic_points: list[float] = []
    general_points: list[float] = []
    detail: list[dict] = []
    for item, reply in zip(items, replies):
        if item.method == "exact" or item.kind in {"short", "math", "general"} and item.method != "judge":
            points = exact_points(reply, item.answer)
        elif item.group == "general":
            points = exact_points(reply, item.answer)
        else:
            points = judge_points(teacher, item, reply) if teacher is not None else exact_points(reply, item.answer)
        bucket = general_points if item.group == "general" else topic_points
        bucket.append(points)
        detail.append(
            {
                "id": item.id,
                "group": item.group,
                "kind": item.kind,
                "points": round(points, 2),
                "q": item.question[:160],
                "reply": (reply or "")[:300],
            }
        )

    def _avg(points: list[float]) -> float:
        if not points:
            return 0.0
        return 10.0 * (sum(points) / len(points))

    return ScoreReport(
        topic_score=round(_avg(topic_points), 2),
        general_score=round(_avg(general_points), 2),
        topic_n=len(topic_points),
        general_n=len(general_points),
        detail=detail,
    )


def _item_dict(item: TestItem) -> dict:
    return {
        "kind": item.kind,
        "question": item.question,
        "answer": item.answer,
        "book": item.book,
        "id": item.id,
        "group": item.group,
        "method": item.method,
        "reasoning": item.reasoning,
    }


def load_topic_test(topic: str) -> list[TestItem]:
    path = topic_test_path(topic)
    if not path.exists():
        return []
    try:
        return [TestItem(**row) for row in json.loads(path.read_text(encoding="utf-8"))]
    except Exception:
        return []


def save_topic_test(topic: str, items: list[TestItem]) -> None:
    topic_test_path(topic).write_text(
        json.dumps([_item_dict(item) for item in items], indent=2),
        encoding="utf-8",
    )


def ensure_topic_test(
    topic: str,
    teacher,
    n_open: int = 12,
    n_short: int = 8,
    rounds: int = 1,
    n_open_round2: int = 6,
    n_short_round2: int = 4,
) -> list[TestItem]:
    """
    Create the held-out quiz once. Later calls return the same file.

    Questions that already exist as training pairs are dropped, so the quiz
    cannot leak into training. Retries once with a smaller request, because a
    single truncated reply should not end an overnight run.
    """
    from .curriculum import TOPIC_SYSTEM, question_key
    from .data_gen import _extract_json, load_topic_pairs

    topic = (topic or "").strip()
    if len(topic) < 3:
        raise ValueError(
            f"“{topic}” is too short to be a topic. Type something like "
            "'medieval history' or 'Python coding'."
        )

    existing = load_topic_test(topic)
    if any(item.group == "topic" for item in existing):
        return existing

    training_keys = {question_key(pair.question) for pair in load_topic_pairs(topic)}
    avoid = "\n".join(f"- {pair.question}" for pair in load_topic_pairs(topic)[:30]) or "- (none yet)"
    items: list[TestItem] = []
    seen: set[str] = set()

    # Ask for the quiz in two batches so a big quiz does not get truncated, and
    # so a single bad reply cannot leave a 4-question quiz behind. A small quiz
    # makes the score jump around by many points for no real reason.
    wanted = max(2, int(rounds))
    batches = [(n_open, n_short)]
    if wanted > 1:
        for _ in range(wanted - 1):
            batches.append((n_open_round2, n_short_round2))

    for want_open, want_short in batches:
        prompt = (
            HELD_OUT_PROMPT.replace("{topic}", topic)
            .replace("{avoid}", avoid)
            .replace("{n_open}", str(want_open))
            .replace("{n_short}", str(want_short))
            .replace("{{", "{")
            .replace("}}", "}")
        )
        data = None
        for attempt in range(2):
            try:
                content, finish = teacher.ask(
                    prompt,
                    max_tokens=1800 if attempt == 0 else 1200,
                    temperature=0.4,
                    system=TOPIC_SYSTEM,
                )
            except Exception:
                continue
            if content and finish != "length":
                data = _extract_json(content)
                if isinstance(data, dict):
                    break
            # Retry once at a smaller size if the reply was cut off.
            prompt = prompt.replace(
                f"Write {want_open} open questions and {want_short} short questions.",
                f"Write {max(2, want_open // 2)} open questions and {max(2, want_short // 2)} short questions.",
            )
        if not isinstance(data, dict):
            continue

        def _add(raw: dict, kind: str, method: str) -> None:
            question = str(raw.get("q") or raw.get("question") or "").strip()
            answer = str(raw.get("a") or raw.get("answer") or "").strip()
            key = question_key(question)
            if len(question) < 12 or len(answer) < 1 or not key or key in seen or key in training_keys:
                return
            if not question.endswith("?"):
                return
            seen.add(key)
            items.append(
                TestItem(
                    kind=kind,
                    group="topic",
                    method=method,
                    question=question,
                    answer=answer,
                    reasoning=str(raw.get("reasoning") or ""),
                    id=f"{kind}-{len(items)}",
                )
            )

        for raw in data.get("open") or []:
            if isinstance(raw, dict):
                _add(raw, "open", "judge")
        for raw in data.get("short") or []:
            if isinstance(raw, dict):
                _add(raw, "short", "exact")

    if not items:
        raise RuntimeError(
            f"The teacher did not return a usable held-out quiz for {topic}. "
            "Check the teacher connects and try a more specific topic."
        )
    items.extend(GENERAL_SLICE)
    save_topic_test(topic, items)
    return items
