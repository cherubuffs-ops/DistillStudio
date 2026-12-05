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


# A number the answer is really about, not digits buried inside a word.
# "DDR5", "PCIe", "RTX 5070 Ti" and "AM5" all contain digits, but those digits
# are part of a name, not a quantity the answer has to agree on. Searching for
# a bare number matched "5" inside "DDR5" and then accepted any reply that
# contained a 5 anywhere, which scored "16GB DDR4" as a correct answer to
# "DDR5". Numbers must stand alone, with no letter or digit touching them.
_NUM = re.compile(r"(?<![A-Za-z0-9])-?\d+(?:\.\d+)?(?![A-Za-z0-9])")


def numeric_match(answer: str, expected: str) -> bool:
    """
    True when every number the key asks for appears in the answer.

    All of them, not just the last one: a key saying "PCI Express 5.0, Ryzen
    7000 series" was passing an answer that mentioned 5.0 but never 7000,
    because only the final number was compared.

    Numbers are read as standalone tokens, so "AM5" does not satisfy a key that
    asks for "5.0", and "DDR4" does not satisfy "DDR5".
    """
    want = _NUM.findall(expected.replace(",", ""))
    got = _NUM.findall(answer.replace(",", ""))
    if not want or not got:
        return False
    try:
        have = [float(g) for g in got]
        return all(any(abs(g - float(w)) < 1e-6 for g in have) for w in want)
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
    # Short, objectively checkable facts a correct answer must contain. These
    # make open answers markable without trusting the judge alone.
    facts: list[str] = field(default_factory=list)
    # Exactly one of: "source-backed", "computed", "unverified".
    label: str = "unverified"
    source_url: str = ""
    source_title: str = ""
    # The evidence text the key was written from, kept for the review screen.
    snippet: str = ""
    # False when Marcus removed it, or the answer-key check flagged it.
    usable: bool = True
    flag: str = ""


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
    # A wider slice: four questions moved 25 points each, which is noise, not a
    # measurement. These are all exact-checkable, so no model is involved.
    TestItem(
        kind="general",
        group="general",
        method="exact",
        question="What is 7 * 6? Reply with just the number.",
        answer="42",
        id="general-mul2",
    ),
    TestItem(
        kind="general",
        group="general",
        method="exact",
        question="What is 144 / 12? Reply with just the number.",
        answer="12",
        id="general-div",
    ),
    TestItem(
        kind="general",
        group="general",
        method="exact",
        question="What is 9 + 15 + 6? Reply with just the number.",
        answer="30",
        id="general-add3",
    ),
    TestItem(
        kind="general",
        group="general",
        method="exact",
        question="What is 100 - 37? Reply with just the number.",
        answer="63",
        id="general-sub2",
    ),
    TestItem(
        kind="general",
        group="general",
        method="exact",
        question="Reply with exactly this one word and nothing else: walnut",
        answer="walnut",
        id="general-word2",
    ),
    TestItem(
        kind="general",
        group="general",
        method="exact",
        question="Reply with exactly this one word and nothing else: lantern",
        answer="lantern",
        id="general-word3",
    ),
    TestItem(
        kind="general",
        group="general",
        method="exact",
        question="Is 17 a prime number? Reply yes or no.",
        answer="yes",
        id="general-yesno",
    ),
    TestItem(
        kind="general",
        group="general",
        method="exact",
        question="Is 21 an even number? Reply yes or no.",
        answer="no",
        id="general-yesno2",
    ),
]

# A round is thrown away if general ability falls more than this. Small models
# lose their manners first, and that is worth catching even when the topic wins.
MAX_GENERAL_DROP = 15.0

JUDGE_SYSTEM = "You check one answer against a reference. You reply with JSON only."

# A verdict, not a 0-10 score. A small model can decide "right, partly, wrong"
# far more reliably than it can put a number on quality, and a verdict is
# something the app can second-check with an objective key-fact count.
JUDGE_PROMPT = """Decide whether the student answer is right about the facts in the reference.

Question: {q}
Reference answer: {a}
Student answer: {reply}

Rules:
- "correct" only if every important fact in the reference is present and nothing is invented.
- "partial" if some facts are right but something important is missing.
- "wrong" if a key fact is wrong, missing, or the answer is about something else.
- Judge the facts, not the writing style.

Reply with JSON only, in exactly this shape:
{{"verdict": "correct", "reason": "one short sentence"}}"""

HELD_OUT_PROMPT = """Write a quiz that will be hidden from training.

Topic: {topic}
Do not ask any of these questions:
{avoid}

Write {n_open} open questions and {n_short} short questions.
For each open question give 1 to 3 short "facts". A fact is a keyword or short
phrase a correct answer must contain, not a sentence. Examples: "evaporation",
"1919", "photosynthesis", "carbon dioxide", "the Treaty of Versailles".
Keep each fact under 4 words. They are matched against the student answer
automatically, so use the exact word or number a correct answer would say.
Short questions need an answer of at most 6 words (a name, a place, or a year).

Reply with JSON only:
{{"open": [{{"q": "...", "a": "...", "facts": ["...", "..."]}}], "short": [{{"q": "...", "a": "..."}}]}}"""

# Bumped whenever the quiz format changes. A quiz without facts can still be
# used, but its score leans on the teacher's judgement alone.
QUIZ_VERSION = 2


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
    # Items the teacher could not grade and that had no facts to check against.
    # They are left out of both averages and reported on the results screen.
    unscored: int = 0
    # Verified = source-backed or computed questions. Unverified = teacher only.
    verified_score: float = 0.0
    verified_n: int = 0
    unverified_score: float = 0.0
    unverified_n: int = 0


def _clamp_score(value: object) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(10.0, number))


def exact_points(reply: str, expected: str) -> float:
    """
    10 if the expected answer is present as a whole word, else 0.

    Whole-word matching matters: the old substring test scored "no" as present
    in "I do not know", and "12" inside "2012". Numbers and words are both
    checked on word boundaries now.

    A key that is a bare quantity ("330", "5.0") is checked as a number. A key
    that merely contains digits inside a name ("DDR5", "AM5", "PCIe 5.0") is
    checked as words, because the name is the answer: "DDR4" is a different
    product from "DDR5", not a number that is close to it.
    """
    reply = (reply or "").strip()
    expected = (expected or "").strip()
    if not reply or not expected:
        return 0.0

    # Only a key that is essentially just a number is graded as a number.
    bare_number = bool(_NUM.fullmatch(expected.replace(",", "")))
    if bare_number and numeric_match(reply, expected):
        return 10.0

    want = re.sub(r"[^a-z0-9]+", " ", expected.lower()).strip()
    if not want:
        return 0.0
    folded = re.sub(r"[^a-z0-9]+", " ", reply.lower()).strip()
    pattern = r"(?<![a-z0-9])" + re.escape(want) + r"(?![a-z0-9])"
    if re.search(pattern, folded):
        return 10.0

    # A longer key that names several numbers ("Ryzen 7000 series with PCI
    # Express 5.0") is not a phrase to copy verbatim, but the numbers in it are
    # still the point of the answer. Every one of them must appear. This is safe
    # now that numbers are matched as standalone tokens: "DDR4" no longer
    # satisfies "DDR5", so the DDR4 answer cannot sneak through on "3200MHz".
    if _NUM.findall(expected) and numeric_match(reply, expected):
        return 10.0
    return 0.0


def exact_reason(reply: str, expected: str) -> str:
    """Short human wording for the item list: found, or not found."""
    return "found in the reply" if exact_points(reply, expected) == 10.0 else "not found in the reply"


_FACT_STOP = {
    "the", "a", "an", "of", "to", "and", "in", "is", "are", "was", "were", "it",
    "that", "for", "on", "as", "with", "by", "be", "from", "into", "or", "its",
    "this", "these", "their", "they", "can", "will", "when", "which", "at", "than",
}


def _fact_words(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    out = set()
    for word in words:
        if len(word) > 3 and word.endswith("s"):
            word = word[:-1]
        if word not in _FACT_STOP and len(word) > 2:
            out.add(word)
    return out


def _fact_present(reply_text: str, fact: str) -> bool:
    """
    Is this fact present in the answer?

    Exact substring matching is far too strict: a correct answer says
    "evaporation, condensation and precipitation" where the fact says
    "Evaporation turns liquid water into vapor". A fact counts as present when
    its key terms are covered, or when a number in it appears exactly.
    """
    numbers = re.findall(r"\d+(?:\.\d+)?", fact)
    reply_numbers = set(re.findall(r"\d+(?:\.\d+)?", reply_text))
    if numbers:
        # A fact with a number needs that number to be right.
        if not all(n in reply_numbers for n in numbers):
            return False
    fact_terms = _fact_words(fact)
    if not fact_terms:
        return numbers and all(n in reply_numbers for n in numbers)
    reply_terms = _fact_words(reply_text)
    overlap = len(fact_terms & reply_terms) / len(fact_terms)
    return overlap >= 0.5 or fact.lower().strip() in reply_text


def _facts_hit(reply: str, facts: list[str]) -> int:
    """How many of the required facts appear in the answer."""
    text = (reply or "").lower()
    return sum(1 for fact in facts if fact and _fact_present(text, fact))


def judge_verdict(teacher, item: TestItem, reply: str, budget=None) -> str:
    """Ask the teacher for correct / partial / wrong. Returns "" if unreadable."""
    from .data_gen import _extract_json

    prompt = (
        JUDGE_PROMPT.replace("{q}", item.question)
        .replace("{a}", item.answer)
        .replace("{reply}", (reply or "")[:1200])
    )
    prompt = prompt.replace("{{", "{").replace("}}", "}")
    for _ in range(2):
        if budget is not None and not budget.allow(prompt, 120):
            return ""
        content, finish = teacher.ask(
            prompt, max_tokens=120, temperature=0.0, system=JUDGE_SYSTEM
        )
        if budget is not None:
            budget.add(
                getattr(teacher, "last_prompt_tokens", 0),
                getattr(teacher, "last_completion_tokens", 0),
            )
        if not content or finish == "length":
            continue
        data = _extract_json(content)
        if not data:
            continue
        verdict = str(data.get("verdict") or "").strip().lower()
        if verdict in {"correct", "partial", "wrong"}:
            return verdict
    return ""


def judge_score_details(teacher, item: TestItem, reply: str, budget=None) -> tuple[float | None, dict]:
    """
    Score one open answer, combining what can be checked.

    Returns None for points when nothing usable came back: no facts to check
    against and no readable verdict. That item is "unscored" and must be left
    out of the average. Counting an unreadable grade as zero would punish the
    model for the teacher failing to answer.
    """
    facts = item.facts or []
    fact_ratio = _facts_hit(reply, facts) / len(facts) if facts else None
    verdict = judge_verdict(teacher, item, reply, budget=budget)

    # A wrong number is a wrong answer, however the teacher voted. When the key
    # says 330 and the answer says 324, the fact check must not be forgiving
    # about the digits just because the wording matches.
    key_numbers = set(re.findall(r"\d{2,}", item.answer or ""))
    reply_numbers = set(re.findall(r"\d{2,}", reply or ""))
    number_conflict = bool(key_numbers and reply_numbers and not (key_numbers & reply_numbers))
    if number_conflict:
        return 0.0, {
            "verdict": verdict or "unreadable",
            "facts": f"{_facts_hit(reply, facts)}/{len(facts)}" if facts else "",
            "teacher_points": None,
            "fact_points": 0.0,
            "number_conflict": True,
        }

    verdict_points = {"correct": 10.0, "partial": 5.0, "wrong": 0.0}.get(verdict)
    fact_points = None if fact_ratio is None else fact_ratio * 10.0

    if fact_points is not None and verdict_points is not None:
        # The fact check is objective; the judge is the same model that wrote
        # the quiz, so it must not be able to zero a factually complete answer,
        # and it must not be able to inflate an answer that missed the facts.
        if fact_ratio >= 0.999:
            # Every required fact is present. A "wrong" verdict is a
            # disagreement, not proof, so it costs a few points rather than all.
            points = 7.0 if verdict == "wrong" else 10.0
        else:
            points = min(fact_points, verdict_points)
    elif fact_points is not None:
        points = fact_points
    elif verdict_points is not None:
        points = verdict_points
    else:
        points = None

    return points, {
        "verdict": verdict or "unreadable",
        "facts": f"{_facts_hit(reply, facts)}/{len(facts)}" if facts else "",
        "teacher_points": None if verdict_points is None else round(verdict_points, 1),
        "fact_points": None if fact_points is None else round(fact_points, 1),
    }


def score_answers(
    items: list[TestItem],
    replies: list[str],
    teacher,
    budget=None,
    on_progress=None,
    should_stop=None,
    should_pause=None,
) -> ScoreReport:
    """
    Score prepared answers. The student model must already be unloaded.

    Topic items and the general-ability slice are reported separately.
    Open topic items combine an objective fact count with the teacher's verdict.
    Short items are checked exactly, with no model involved.

    `on_progress(done, total)` is called after each answer is graded. Grading a
    couple of hundred answers one at a time by teacher took long enough that the
    screen looked frozen, so the caller can show a live count.

    `should_stop()` is checked before each answer. Grading was where Stop was
    least responsive: a 40-question quiz is 40 separate teacher calls, so the
    flag has to be honoured inside this loop, not only between stages.

    `should_pause()` blocks until the run is resumed, so a pause also takes effect
    between answers rather than after the whole quiz.
    """
    topic_points: list[float] = []
    general_points: list[float] = []
    verified_points: list[float] = []
    unverified_points: list[float] = []
    detail: list[dict] = []
    unscored = 0
    total = len(list(zip(items, replies)))
    for index, (item, reply) in enumerate(zip(items, replies), start=1):
        if should_pause is not None:
            should_pause()
        if should_stop is not None and should_stop():
            break
        checks: dict = {}
        points: float | None
        if item.method == "exact" or item.kind in {"short", "math", "general"} and item.method != "judge":
            points = exact_points(reply, item.answer)
            # Say how this was graded. Leaving "checks" empty made the screen
            # print "no verdict" over a real, deterministic 10 or 0, which reads
            # as if the grader had failed and the points were a guess.
            checks = {
                "verdict": "checked exactly" if points else "answer not found",
                "basis": "exact",
                "expected": item.answer[:120],
            }
        elif item.group == "general":
            points = exact_points(reply, item.answer)
        elif teacher is not None:
            points, checks = judge_score_details(teacher, item, reply, budget=budget)
        else:
            points = exact_points(reply, item.answer)

        if points is None:
            # Nothing verifiable came back. Do not count it as a failure.
            unscored += 1
        else:
            bucket = general_points if item.group == "general" else topic_points
            bucket.append(points)
            if item.group != "general":
                if item.label in {"source-backed", "computed"}:
                    verified_points.append(points)
                else:
                    unverified_points.append(points)
        detail.append(
            {
                "id": item.id,
                "group": item.group,
                "kind": item.kind,
                "label": item.label,
                "source_url": item.source_url,
                "source_title": item.source_title,
                "snippet": item.snippet[:600],
                "points": None if points is None else round(points, 2),
                "unscored": points is None,
                "q": item.question[:300],
                "expected": item.answer[:300],
                "facts": list(item.facts),
                "reply": (reply or "")[:600],
                "checks": checks,
            }
        )
        if on_progress is not None:
            try:
                on_progress(index, total)
            except Exception:
                # A broken callback must never break scoring.
                pass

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
        unscored=unscored,
        verified_score=round(_avg(verified_points), 2),
        verified_n=len(verified_points),
        unverified_score=round(_avg(unverified_points), 2),
        unverified_n=len(unverified_points),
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
        "facts": list(item.facts),
        "label": item.label,
        "source_url": item.source_url,
        "source_title": item.source_title,
        "snippet": item.snippet[:2000],
        "usable": item.usable,
        "flag": item.flag,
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


GROUND_PROMPT = """You are writing an answer key using ONLY the evidence below.

Question: {q}
Evidence:
\"\"\"
{evidence}
\"\"\"

Using only the evidence, reply with JSON:
{{"answer": "one or two sentences", "facts": ["short fact", "short fact"]}}

Rules:
- Every fact must be a short keyword or number that appears in the evidence, 1 to 4 words.
- Give 1 to 3 facts. Do not use facts that only repeat words from the question.
- If the evidence does not answer the question, reply with exactly NOT_FOUND and nothing else."""

CHECK_PROMPT = """Answer this question from your own knowledge in one short sentence.
Do not explain, do not add caveats, just answer.

Question: {q}"""


def ground_quiz(
    items: list[TestItem],
    teacher,
    settings: dict,
    budget=None,
    log=None,
    should_stop=None,
    should_pause=None,
) -> list[TestItem]:
    """
    Replace teacher-written keys with keys grounded in real sources.

    Runs once, when the quiz is written. Every topic item ends up labelled
    source-backed, computed, or unverified, and the label comes from the
    evidence, never from the model claiming it is right.

    `should_stop()` is checked before each item. This pass makes one source lookup
    and one teacher call per question, so a 40-question quiz is dozens of network
    round trips; without the check, Stop appeared to do nothing here.

    `should_pause()` blocks between items, so a paused run does not keep spending
    lookups and teacher calls behind the user's back.
    """
    from . import sources as src
    from .data_gen import _extract_json

    log = log or (lambda _m: None)
    out: list[TestItem] = []
    for item in items:
        if should_pause is not None:
            should_pause()
        if should_stop is not None and should_stop():
            # Keep what has not been checked yet, so nothing is silently lost.
            out.append(item)
            continue
        if item.group != "topic":
            out.append(item)
            continue

        evidence = src.gather(item.question, settings)
        if evidence.label == "computed":
            item.label = "computed"
            item.answer = evidence.note.replace("Solved with sympy: ", "").strip() or item.answer
            item.facts = [item.answer]
            item.snippet = evidence.snippets[0].text if evidence.snippets else ""
            out.append(item)
            continue

        if evidence.label != "source-backed":
            item.label = "unverified"
            item.flag = "Teacher wrote this key; no source confirmed it."
            out.append(item)
            continue

        snippet_text = "\n\n".join(s.text for s in evidence.snippets)[:2600]
        prompt = GROUND_PROMPT.replace("{q}", item.question).replace("{evidence}", snippet_text)
        prompt = prompt.replace("{{", "{").replace("}}", "}")
        content = ""
        for attempt in range(2):
            if budget is not None and not budget.allow(prompt, 400):
                break
            try:
                content, finish = teacher.ask(
                    prompt, max_tokens=400, temperature=0.0, system=JUDGE_SYSTEM
                )
            except Exception:
                continue
            if budget is not None:
                budget.add(
                    getattr(teacher, "last_prompt_tokens", 0),
                    getattr(teacher, "last_completion_tokens", 0),
                )
            if content and finish != "length":
                break
            content = ""

        if not content or "NOT_FOUND" in content.upper():
            item.label = "unverified"
            item.flag = "The sources did not answer this question."
            out.append(item)
            continue

        data = _extract_json(content)
        answer = str((data or {}).get("answer") or "").strip()
        facts = [str(f).strip() for f in ((data or {}).get("facts") or []) if str(f).strip()][:3]
        if not answer or not facts or not src.facts_supported(facts, evidence.snippets, item.question):
            item.label = "unverified"
            item.flag = "The source did not clearly support the key facts."
            out.append(item)
            continue

        # The link must be the page the facts came from, and that page must be
        # about the thing the question asks about.
        best = src.best_snippet_for(facts, evidence.snippets) or evidence.snippets[0]
        if not src.relates_to_question(best, item.question, facts):
            item.label = "unverified"
            item.flag = "The best match was not about this question, so it was not used."
            out.append(item)
            continue
        # A key that introduces a year the question never mentioned is probably
        # about a different event, even when the page itself is relevant.
        question_years = set(re.findall(r"\b(1[0-9]{3}|20[0-9]{2})\b", item.question))
        key_years = set(re.findall(r"\b(1[0-9]{3}|20[0-9]{2})\b", answer))
        if question_years and key_years and not (question_years & key_years):
            item.label = "unverified"
            item.flag = "The key answered with a different date than the question asked about."
            out.append(item)
            continue
        # The key must mention the specific event the question names. "Fourth
        # Crusade" answered with a 1453 Ottoman capture is a different event,
        # however well sourced the page is.
        event_words = {
            w.lower()
            for w in re.findall(r"[A-Za-z]+", item.question)
            if w.lower() in {"crusade", "crusades", "fall", "sack", "plague", "schism", "dynasty", "siege", "battle"}
        }
        if event_words:
            answer_blob = (answer + " " + " ".join(facts)).lower()
            if not any(word in answer_blob for word in event_words):
                item.label = "unverified"
                item.flag = "The key was about a different event than the question named."
                out.append(item)
                continue
        if not src.facts_supported(facts, [best], item.question):
            item.label = "unverified"
            item.flag = "The facts were not found on the linked page."
            out.append(item)
            continue

        item.answer = answer
        item.facts = facts
        item.label = "source-backed"
        item.source_url = best.url
        item.source_title = best.title
        item.snippet = best.text[:1500]
        item.flag = ""
        out.append(item)

    counts: dict[str, int] = {}
    for item in out:
        if item.group == "topic":
            counts[item.label] = counts.get(item.label, 0) + 1
    log("Quiz labels: " + ", ".join(f"{counts[key]} {key}" for key in sorted(counts)))
    return out


def answer_key_check(
    items: list[TestItem],
    teacher,
    budget=None,
    should_stop=None,
    should_pause=None,
) -> list[TestItem]:
    """
    Ask the teacher every source-backed question again without showing the key.

    A question it answers differently is likely a bad question or a bad key, so
    it is flagged and dropped from scoring by default. A consistency check, not
    a source of truth.
    """
    for item in items:
        if should_pause is not None:
            should_pause()
        if should_stop is not None and should_stop():
            break
        if item.group != "topic" or item.label != "source-backed":
            continue
        prompt = CHECK_PROMPT.replace("{q}", item.question)
        if budget is not None and not budget.allow(prompt, 200):
            continue
        try:
            content, finish = teacher.ask(
                prompt, max_tokens=200, temperature=0.0, system=JUDGE_SYSTEM
            )
        except Exception:
            continue
        if budget is not None:
            budget.add(
                getattr(teacher, "last_prompt_tokens", 0),
                getattr(teacher, "last_completion_tokens", 0),
            )
        if not content or finish == "length":
            continue
        if _facts_hit(content, item.facts) == 0:
            # Its own answer missed every saved fact, so the key may be wrong.
            item.usable = False
            item.flag = (
                "The teacher answered this differently when asked again, so the key may be wrong."
            )
    return items


def usable_topic_items(items: list[TestItem]) -> list[TestItem]:
    return [i for i in items if i.group != "topic" or i.usable]



def ensure_topic_test(
    topic: str,
    teacher,
    n_open: int = 12,
    n_short: int = 8,
    rounds: int = 1,
    n_open_round2: int = 6,
    n_short_round2: int = 4,
    budget=None,
    should_stop=None,
    should_pause=None,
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
        # A quiz written by an older version has no facts, so open answers
        # would rest on the teacher's judgement alone. Say so rather than
        # silently scoring it a different way.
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
        # Writing the quiz is two teacher calls of up to 1,800 tokens each, so it
        # is one of the slowest single steps. Check the flag between batches.
        if should_pause is not None:
            should_pause()
        if should_stop is not None and should_stop():
            break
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
            if budget is not None and not budget.allow(prompt, 1800):
                return items + GENERAL_SLICE if items else []
            try:
                content, finish = teacher.ask(
                    prompt,
                    max_tokens=1800 if attempt == 0 else 1200,
                    temperature=0.4,
                    system=TOPIC_SYSTEM,
                )
            except Exception:
                continue
            if budget is not None:
                budget.add(
                    getattr(teacher, "last_prompt_tokens", 0),
                    getattr(teacher, "last_completion_tokens", 0),
                )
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
            # A question does not have to end in a question mark. Teachers write
            # "Explain how clouds form" as often as "How do clouds form?", and
            # rejecting those threw away most of a perfectly good quiz.
            #
            # A short answer must be short. The prompt asks for at most 6 words,
            # but Grok once returned "AM5 Ryzen 7000 series processors added
            # support for PCI Express 5.0" as the key for a short question. Graded
            # exactly, that can only be answered by copying the whole sentence,
            # so the item is unusable. Demote it to an open question, which a
            # judge grades on meaning, rather than silently scoring every real
            # answer zero or letting a number coincidence score it ten.
            if len(answer.split()) > 6 and kind == "short":
                kind, method = "open", "judge"
            facts = []
            for fact in raw.get("facts") or []:
                text = str(fact).strip().strip(".,;")
                # Keyword-style facts only. A whole sentence cannot be matched
                # against a paraphrased answer, and pretending it can produces
                # a score that is really just "did you copy the wording".
                if 2 <= len(text) <= 60 and len(text.split()) <= 5:
                    facts.append(text)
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
                    facts=facts[:4],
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
