"""
Check topic generation without a teacher model and without the book library.

Run:  .venv\\Scripts\\python.exe tools\\topic_logic_test.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distillstudio import data_gen, distill  # noqa: E402

PASS, FAIL = "[ok]", "[FAIL]"
failures = 0


def check(label: str, condition: bool, detail: str = "") -> None:
    global failures
    if condition:
        print(f"{PASS} {label}" + (f"  ({detail})" if detail else ""))
    else:
        failures += 1
        print(f"{FAIL} {label}" + (f"  ({detail})" if detail else ""))


class FakeTeacher:
    """Returns a scripted outline, one truncated reply, one bad reply, then good JSON."""

    def __init__(self) -> None:
        self.counts: dict[str, int] = {}

    def ask(self, prompt: str, max_tokens: int = 1600, temperature: float = 0.8, system: str | None = None):
        if "Plan a curriculum" in prompt:
            payload = {
                "subtopics": [
                    {"title": "Feudalism", "focus": "Land in exchange for service."},
                    {"title": "The Crusades", "focus": "Why Latin Christendom marched east."},
                    {"title": "The Black Death", "focus": "How the plague changed labour."},
                ]
            }
            return json.dumps(payload), "stop"

        if "Feudalism" in prompt:
            title = "Feudalism"
        elif "The Crusades" in prompt:
            title = "The Crusades"
        else:
            title = "The Black Death"
        self.counts[title] = self.counts.get(title, 0) + 1
        n = self.counts[title]

        if title == "The Black Death" and n == 1:
            return "truncated junk that must not be saved", "length"
        if title == "The Crusades" and n == 1:
            return "this is not json", "stop"
        if title == "Feudalism":
            return json.dumps(
                {
                    "pairs": [
                        {
                            "q": "What did a vassal owe his lord?",
                            "reasoning": "1. A lord granted land to a vassal. 2. In return the vassal owed military service and counsel. 3. That bargain is what feudalism meant in practice.",
                            "a": "A vassal owed service, usually military service, in return for land.",
                        },
                        {
                            "q": "What did a vassal owe his lord?",
                            "reasoning": "1. This repeats the previous question. 2. Duplicate questions must be dropped. 3. Keeping both would train the same fact twice.",
                            "a": "The same duty as the first question.",
                        },
                        {"q": "Short?", "reasoning": "no", "a": "x"},
                        {
                            "q": "How was a fief different from allodial land?",
                            "reasoning": "1. A fief was held from a lord and could be taken back. 2. Allodial land was owned outright. 3. The difference is whether a superior stood above the holder.",
                            "a": "A fief was held from a lord, while allodial land was owned outright.",
                        },
                    ]
                }
            ), "stop"
        if title == "The Crusades":
            return json.dumps(
                {
                    "pairs": [
                        {
                            "q": "What was the stated aim of the First Crusade?",
                            "reasoning": "1. Urban II preached the crusade in 1095. 2. He asked knights to help eastern Christians. 3. The public goal he named was recovering Jerusalem.",
                            "a": "The stated aim was to recover Jerusalem and help eastern Christians.",
                        }
                    ]
                }
            ), "stop"
        return json.dumps(
            {
                "pairs": [
                    {
                        "q": "What was the Black Death?",
                        "reasoning": "1. It was a plague pandemic in the 14th century. 2. It killed a huge share of Europe's people. 3. Labour became scarcer after it passed.",
                        "a": "The Black Death was a 14th-century plague that killed a large part of Europe.",
                    }
                ]
            }
        ), "stop"


def main() -> int:
    print("=== Topic generation rules ===")
    cfg = distill.RoundConfig()
    check("pairs per book chunk is 4", cfg.pairs_per_chunk == 4, str(cfg.pairs_per_chunk))
    check("reference books default off", cfg.use_reference is False)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        result = data_gen.generate_topic_pairs(
            FakeTeacher(),
            "medieval history",
            target_pairs=4,
            reference_chunks=[],
            out_root=root,
            pairs_per_call=2,
            subtopic_count=3,
        )
        pairs = data_gen.load_topic_pairs("medieval history", root)
        questions = [p.question for p in pairs]
        print(result.message)
        check("four usable questions", len(pairs) == 4, str(len(pairs)))
        check("no duplicate questions", len(questions) == len(set(q.lower() for q in questions)))
        check("short question rejected", all(len(q) > 12 for q in questions))
        check("every pair has reasoning", all(len(p.reasoning) >= 40 for p in pairs))
        check("truncated reply was not saved", all("truncated junk" not in p.answer for p in pairs))
        check("attempts counted the retries", result.attempts == 5, str(result.attempts))
        check("two replies failed to parse", result.failures == 2, str(result.failures))
        check("topic is stored", all(p.topic == "medieval history" for p in pairs))
        check("book field stays empty", all(p.book == "" for p in pairs))
        trained = data_gen.assistant_text(pairs[0])
        check("training text includes the steps", "Final answer:" in trained and pairs[0].reasoning[:12] in trained)

    try:
        data_gen.generate_topic_pairs(FakeTeacher(), "  ")
        check("blank topic is rejected", False)
    except ValueError:
        check("blank topic is rejected", True)

    print()
    if failures:
        print(f"{failures} check(s) failed.")
    else:
        print("All checks passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
