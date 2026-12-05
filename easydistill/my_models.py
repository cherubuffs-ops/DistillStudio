"""
Saved models that can keep learning new topics without forgetting old ones.

Each kept result becomes a model with a card: what it learned, how it scored,
and which model it came from. That card is what makes a second topic safe:

  * about 20% of the training data replays the earlier topics, so the model
    keeps practising what it already knew;
  * the new topic is only kept if the older topics' quizzes do not drop much.

Files live in models/<name>/ and are never overwritten. The same base and topic
gets a higher version number instead.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import DATA_DIR

MODELS_DIR = DATA_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

REPLAY_FRACTION = 0.2          # share of training data replayed from earlier topics
MAX_OLD_TOPIC_DROP = 5.0       # points an older topic may fall before a new topic is refused


@dataclass
class ModelCard:
    name: str
    base_repo: str
    topics: list[dict] = field(default_factory=list)   # {topic, before, after, general, run_id, when}
    parent: str = ""
    created: str = ""
    version: int = 1

    @property
    def path(self) -> Path:
        return MODELS_DIR / self.name

    @property
    def adapter_path(self) -> Path:
        return self.path / "adapter"

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "base_repo": self.base_repo,
            "topics": self.topics,
            "parent": self.parent,
            "created": self.created,
            "version": self.version,
        }


def _slug(text: str, limit: int = 28) -> str:
    out = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return out[:limit] or "topic"


def _base_label(repo: str, label: str) -> str:
    """A short name for the base model, e.g. qwen25-3b."""
    source = (label or repo or "model").lower()
    match = re.search(r"(\d+\.?\d*)b", source)
    family = "qwen" if "qwen" in source else ("llama" if "llama" in source else _slug(source, 10))
    if match:
        return f"{family}{match.group(1).replace('.', '')}b"
    return _slug(source, 14)


def next_name(base_repo: str, base_label: str, topic: str) -> tuple[str, int]:
    """A fresh, versioned name. Never reuses an existing folder."""
    stem = f"{_base_label(base_repo, base_label)}-{_slug(topic)}"
    version = 1
    while (MODELS_DIR / f"{stem}-v{version}").exists():
        version += 1
    return f"{stem}-v{version}", version


def list_models() -> list[ModelCard]:
    cards: list[ModelCard] = []
    if not MODELS_DIR.exists():
        return cards
    for path in sorted(MODELS_DIR.iterdir()):
        card_path = path / "model_card.json"
        if not card_path.is_file():
            continue
        try:
            data = json.loads(card_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        cards.append(
            ModelCard(
                name=data.get("name", path.name),
                base_repo=data.get("base_repo", ""),
                topics=data.get("topics", []),
                parent=data.get("parent", ""),
                created=data.get("created", ""),
                version=int(data.get("version", 1)),
            )
        )
    return cards


def load(name: str) -> ModelCard | None:
    return next((card for card in list_models() if card.name == name), None)


def save_card(card: ModelCard) -> None:
    card.path.mkdir(parents=True, exist_ok=True)
    (card.path / "model_card.json").write_text(
        json.dumps(card.as_dict(), indent=2), encoding="utf-8"
    )


def save_from_run(
    adapter_path: str,
    base_repo: str,
    base_label: str,
    topic: str,
    before: float,
    after: float,
    general: float,
    run_id: str,
    parent: str = "",
    teacher: str = "",
) -> ModelCard | None:
    """
    Store a kept adapter as a named model with its card.

    Returns None when the adapter is missing, so a failed save never breaks a run.
    """
    source = Path(adapter_path or "")
    if not source.is_dir():
        return None
    name, version = next_name(base_repo, base_label, topic)
    card = ModelCard(
        name=name,
        base_repo=base_repo,
        parent=parent,
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        version=version,
        topics=[
            {
                "topic": topic,
                "before": round(float(before), 2),
                "after": round(float(after), 2),
                "general": round(float(general), 2),
                "run_id": run_id,
                "teacher": teacher,
                "when": time.strftime("%Y-%m-%d %H:%M"),
                "kept": True,
            }
        ],
    )
    card.path.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copytree(source, card.adapter_path, dirs_exist_ok=True)
    except Exception:
        return None
    save_card(card)
    return card


def add_topic(card: ModelCard, topic: str, before: float, after: float, general: float, run_id: str, teacher: str = "") -> ModelCard:
    """Record a new topic on an existing model, replacing an entry for the same topic."""
    card.topics = [row for row in card.topics if row.get("topic") != topic]
    card.topics.append(
        {
            "topic": topic,
            "before": round(float(before), 2),
            "after": round(float(after), 2),
            "general": round(float(general), 2),
            "run_id": run_id,
            "teacher": teacher,
            "when": time.strftime("%Y-%m-%d %H:%M"),
            "kept": True,
        }
    )
    save_card(card)
    return card


def clone_for_topic(card: ModelCard, topic: str) -> ModelCard:
    """
    A copy of a model ready to learn a new topic, with the old card carried over.

    The old adapter becomes the starting point, so the previous topics stay
    learned; the card keeps their scores for the no-regression check. The
    version climbs from the parent's, so a lineage always reads forward.
    """
    name, local_version = next_name(card.base_repo, card.name, topic)
    child = ModelCard(
        name=name,
        base_repo=card.base_repo,
        topics=list(card.topics),
        parent=card.name,
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        version=max(local_version, card.version + 1),
    )
    child.path.mkdir(parents=True, exist_ok=True)
    if card.adapter_path.exists():
        try:
            shutil.copytree(card.adapter_path, child.adapter_path, dirs_exist_ok=True)
        except Exception:
            pass
    save_card(child)
    return child


def replay_topics(card: ModelCard, exclude: str) -> list[str]:
    """The older topics a new run should keep practising."""
    return [row["topic"] for row in card.topics if row.get("topic") and row.get("topic") != exclude]


def replay_pairs(card: ModelCard, exclude: str, target: int) -> list:
    """
    Up to `target` questions from earlier topics, for replay in training.

    Reusing the saved questions is what stops the model drifting away from what
    it already learned, without inventing new material.
    """
    from . import data_gen

    if target <= 0:
        return []
    topics = replay_topics(card, exclude)
    if not topics:
        return []
    out = []
    per_topic = max(1, target // len(topics))
    for topic in topics:
        pairs = data_gen.load_topic_pairs(topic)
        out.extend(pairs[:per_topic])
    return out[:target]


def regression_against(card: ModelCard, new_scores: dict[str, float]) -> list[str]:
    """
    Older topics that dropped too far, given freshly measured scores.

    An empty list means the new model is safe to keep.
    """
    problems: list[str] = []
    for row in card.topics:
        topic = row.get("topic")
        if not topic or topic not in new_scores:
            continue
        was = float(row.get("after", 0) or 0)
        now = float(new_scores[topic] or 0)
        if was - now > MAX_OLD_TOPIC_DROP:
            problems.append(f"{topic} fell from {was:.0f} to {now:.0f}")
    return problems


def family_tree() -> list[dict]:
    """Flat list with depth, for an indented tree on screen."""
    cards = {card.name: card for card in list_models()}
    children: dict[str, list[str]] = {}
    roots: list[str] = []
    for card in cards.values():
        if card.parent and card.parent in cards:
            children.setdefault(card.parent, []).append(card.name)
        else:
            roots.append(card.name)

    rows: list[dict] = []

    def walk(name: str, depth: int) -> None:
        card = cards.get(name)
        if not card or depth > 6:
            return
        rows.append(
            {
                "name": card.name,
                "depth": depth,
                "topics": [f"{t.get('topic')} {t.get('after', 0):.0f}" for t in card.topics],
                "created": card.created,
            }
        )
        for child in sorted(children.get(name, [])):
            walk(child, depth + 1)

    for root in sorted(roots):
        walk(root, 0)
    return rows
