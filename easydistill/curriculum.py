"""
Turn a topic into a lesson outline and into study questions.

No books are required. Reference notes are optional text the caller may pass
in; this module never reads the library.
"""

from __future__ import annotations

import re

TOPIC_SYSTEM = (
    "You write study questions that teach a topic. "
    "You reply with JSON only and never add commentary."
)

OUTLINE_PROMPT = """Plan a curriculum for this topic.

Topic: {topic}
{reference}

Write {n} distinct subtopics a student needs in order to understand the topic.
Cover the important ideas. Skip trivia and skip questions you cannot answer from established knowledge.

Reply with JSON only, in exactly this shape:
{"subtopics": [{"title": "short name", "focus": "one sentence of what the questions should teach"}]}"""

PAIR_PROMPT = """Write {n} teaching questions for one subtopic.

Topic: {topic}
Subtopic: {title}
What to teach: {focus}
{reference}
{avoid}

Rules:
- Each item has "q", "reasoning", and "a".
- "q" is one question and ends with a question mark.
- "reasoning" is 2 to 5 short steps that reach the answer. Number the steps.
- "a" is the final answer in one or two sentences, and it must contain the actual fact.
- Stay on this subtopic. Do not mention notes, passages, or documents.
- Do not repeat a question, including any listed under Already asked.
- If you are not sure of a precise date, name, or number, ask something you can answer instead of guessing.

Reply with JSON only, in exactly this shape:
{"pairs": [{"q": "...", "reasoning": "1. ... 2. ...", "a": "..."}]}"""


def topic_slug(topic: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (topic or "").strip().lower()).strip("-")
    return (slug or "topic")[:80]


def question_key(question: str) -> str:
    text = (question or "").lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def reference_block(chunks: list[dict] | None) -> str:
    """Optional notes. An empty list means the teacher works from the topic alone."""
    if not chunks:
        return "Reference documents: none. Teach from established knowledge of the topic."
    parts: list[str] = []
    for chunk in chunks[:3]:
        text = str(chunk.get("text") or "").strip()
        if text:
            parts.append(text[:700])
    if not parts:
        return "Reference documents: none. Teach from established knowledge of the topic."
    notes = "\n\n".join(parts)[:1800]
    return (
        "Optional reference notes. Use them when they help. Do not mention the notes.\n"
        f'"""\n{notes}\n"""'
    )


def outline_prompt(topic: str, count: int, reference: str) -> str:
    return (
        OUTLINE_PROMPT.replace("{topic}", topic.strip())
        .replace("{n}", str(count))
        .replace("{reference}", reference)
    )


def pair_prompt(
    topic: str,
    title: str,
    focus: str,
    count: int,
    reference: str,
    avoid: list[str],
) -> str:
    if avoid:
        lines = "\n".join(f"- {q}" for q in avoid[:20])
        avoid_block = f"Already asked (do not repeat these):\n{lines}"
    else:
        avoid_block = "Already asked: none yet."
    return (
        PAIR_PROMPT.replace("{n}", str(count))
        .replace("{topic}", topic.strip())
        .replace("{title}", title.strip())
        .replace("{focus}", (focus or title).strip())
        .replace("{reference}", reference)
        .replace("{avoid}", avoid_block)
    )


def parse_outline(data: dict | None) -> list[dict]:
    if not data:
        return []
    found: list[dict] = []
    seen: set[str] = set()
    for item in data.get("subtopics") or []:
        if isinstance(item, str):
            title = item.strip()
            focus = title
        elif isinstance(item, dict):
            title = str(item.get("title") or item.get("name") or "").strip()
            focus = str(item.get("focus") or item.get("summary") or title).strip()
        else:
            continue
        key = question_key(title)
        if len(title) < 3 or not key or key in seen:
            continue
        seen.add(key)
        found.append({"title": title, "focus": focus or title})
    return found


def accept_pair(raw: dict, seen: set[str]) -> dict | None:
    """Keep one well-formed, new question. Reject empties and duplicates."""
    if not isinstance(raw, dict):
        return None
    question = str(raw.get("q") or raw.get("question") or "").strip()
    answer = str(raw.get("a") or raw.get("answer") or "").strip()
    reasoning = str(
        raw.get("reasoning") or raw.get("steps") or raw.get("explanation") or ""
    ).strip()
    if not question.endswith("?"):
        # Teachers write "Explain how X works" as often as "How does X work?".
        # Both are useful training questions, so accept either.
        if not re.match(r"^(explain|describe|compare|define|summari[sz]e|list|give|show|calculate|outline|state|identify)\b", question, re.I):
            return None
    if len(question) < 12 or len(answer) < 2 or len(reasoning) < 40:
        return None
    key = question_key(question)
    if len(key) < 8 or key in seen:
        return None
    seen.add(key)
    return {"q": question, "reasoning": reasoning, "a": answer}


def pairs_from_payload(data: dict | None, seen: set[str]) -> list[dict]:
    if not data:
        return []
    raw_items = data.get("pairs") or data.get("questions") or data.get("items") or []
    if not isinstance(raw_items, list):
        return []
    kept: list[dict] = []
    for raw in raw_items:
        item = accept_pair(raw, seen)
        if item:
            kept.append(item)
    return kept
