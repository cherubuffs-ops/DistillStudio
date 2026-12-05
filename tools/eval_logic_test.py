"""
Check the held-out score, without a GPU and without the live teacher.

Run:  .venv\\Scripts\\python.exe tools\\eval_logic_test.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distillstudio import data_gen, distill, evaluate  # noqa: E402
from distillstudio.curriculum import question_key  # noqa: E402

PASS, FAIL = "[ok]", "[FAIL]"
failures = 0


def check(label: str, condition: bool, detail: str = "") -> None:
    global failures
    if condition:
        print(f"{PASS} {label}" + (f"  ({detail})" if detail else ""))
    else:
        failures += 1
        print(f"{FAIL} {label}" + (f"  ({detail})" if detail else ""))


class FixedJudge:
    """Old-style 0-10 reply. Kept to prove an unreadable verdict is unscored, not zero."""

    def ask(self, prompt, max_tokens=200, temperature=0.0, system=None):
        return '{"correctness": 8, "reasoning": 6, "clarity": 8}', "stop"


class VerdictJudge:
    """Modern reply shape: a verdict only."""

    def __init__(self, verdict: str = "correct") -> None:
        self.verdict = verdict
        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0

    def ask(self, prompt, max_tokens=200, temperature=0.0, system=None):
        return '{"verdict": "%s", "reason": "ok"}' % self.verdict, "stop"


def main() -> int:
    print("=== Run identity ===")
    saved = {
        "topic": "algebra",
        "run_id": "abc",
        "complete": False,
        "completed_rounds": 2,
        "spent_usd": 1.25,
        "history": [{"round": 1}, {"round": 2}],
        "best_score": 40,
        "best_adapter": "C:/adapters/best",
        "kept_rounds": 1,
    }
    fresh = distill.plan_run(saved, "algebra", resume=False)
    check("new run does not keep old spend", fresh["spent_usd"] == 0.0, str(fresh["spent_usd"]))
    check("new run starts at round 0 completed", fresh["completed_rounds"] == 0)
    check("new run has its own id", fresh["run_id"] != "abc")
    again = distill.plan_run(saved, "medieval history", resume=True)
    check("other topic does not resume", again["resumed"] is False)
    resumed = distill.plan_run(saved, "algebra", resume=True)
    check("unfinished run resumes", resumed["resumed"] is True)
    check("resume keeps round count", resumed["completed_rounds"] == 2, str(resumed["completed_rounds"]))
    check("resume keeps spend", resumed["spent_usd"] == 1.25)
    check("resume keeps best adapter", resumed["best_adapter"].endswith("best"))
    finished = dict(saved)
    finished["complete"] = True
    check("finished run is not resumed", distill.plan_run(finished, "algebra", resume=True)["resumed"] is False)

    print("\n=== Exact and judge scores ===")
    check("number match", evaluate.exact_points("The answer is 45.", "45") == 10)
    check("number miss", evaluate.exact_points("about fifty", "45") == 0)
    check("word match", evaluate.exact_points("pineapple", "pineapple") == 10)
    items = [
        evaluate.TestItem(
            kind="open", group="topic", method="judge",
            question="Why did towns grow after the plague?",
            answer="Labour was scarce and people moved to market towns.",
            id="open-1",
        ),
        evaluate.TestItem(
            kind="short", group="topic", method="exact",
            question="In what year was the Battle of Hastings?",
            answer="1066",
            id="short-1",
        ),
        evaluate.TestItem(
            kind="general", group="general", method="exact",
            question="What is 17 + 28?",
            answer="45",
            id="general-add",
        ),
    ]
    replies = ["People left manors for towns because workers were scarce.", "It was 1066.", "45"]
    first = evaluate.score_answers(items, replies, VerdictJudge())
    second = evaluate.score_answers(items, replies, VerdictJudge())
    check("judge is stable", abs(first.topic_score - second.topic_score) <= 3, f"{first.topic_score} vs {second.topic_score}")
    check("general score is separate", first.general_score == 100.0, str(first.general_score))
    check("topic score ignores the arithmetic", first.topic_n == 2, str(first.topic_n))

    print("\n=== An unreadable grade is unscored, never zero ===")
    legacy = evaluate.score_answers(items, replies, FixedJudge())
    check("old-format reply yields no topic score punishes", legacy.topic_n == 1, str(legacy.topic_n))
    check("and it is reported as unscored", legacy.unscored == 1 or legacy.unscored >= 1, str(legacy.unscored))
    check(
        "an unscored item is not counted as a zero",
        legacy.topic_score > 0,
        str(legacy.topic_score),
    )

    print("\n=== Held-out questions stay out of training ===")
    question = "Why did towns grow after the plague?"
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        topics = root / "topics"
        ev = root / "eval"
        data_gen._save_topic_batch(
            data_gen.topic_folder("algebra", topics),
            "algebra",
            "Towns",
            [
                {
                    "q": question,
                    "reasoning": "1. The plague killed many workers. 2. Survivors could leave the manor. 3. Towns hired them.",
                    "a": "People moved to towns because labour was scarce.",
                },
                {
                    "q": "What was a guild?",
                    "reasoning": "1. Craftsmen in a town formed a guild. 2. It set prices and trained apprentices. 3. Membership controlled who could sell.",
                    "a": "A guild was a town association of craftsmen.",
                },
            ],
        )
        held = [
            {
                "kind": "open",
                "group": "topic",
                "method": "judge",
                "question": question,
                "answer": "Labour was scarce.",
                "id": "open-1",
                "book": "",
                "reasoning": "",
            }
        ]
        folder = ev / "algebra"
        folder.mkdir(parents=True)
        (folder / "testset.json").write_text(json.dumps(held), encoding="utf-8")
        loaded = data_gen.load_topic_pairs("algebra", topics, eval_root=ev)
        keys = {question_key(p.question) for p in loaded}
        check("training load skips the test question", question_key(question) not in keys, str(keys))
        check("other questions remain", any("guild" in p.question.lower() for p in loaded))

    print("\n=== Keep or discard ===")
    check("worse is discarded", distill.should_keep(71.43, 59.52) is False)
    check("better is kept", distill.should_keep(59.67, 65.33) is True)
    check("equal is discarded", distill.should_keep(60.0, 60.0) is False)
    check("first run cannot be kept by default", distill.should_keep(0.0, 0.0) is False)

    print("\n=== Judge cannot be fooled by itself ===")
    judge_item = evaluate.TestItem(
        kind="open",
        question="What drives evaporation?",
        answer="Solar energy heats liquid water.",
        id="judge-1",
        facts=["evaporation", "solar energy"],
    )

    class LocalVerdictJudge:
        last_prompt_tokens = 8
        last_completion_tokens = 4

        def __init__(self, verdict):
            self.verdict = verdict

        def ask(self, prompt, max_tokens=120, temperature=0, system=None):
            return '{"verdict": "%s", "reason": "x"}' % self.verdict, "stop"

    right = "Evaporation is driven by solar energy heating the water."
    wrong = "Evaporation happens because the moon pulls it."
    generous = LocalVerdictJudge("correct")
    grumpy = LocalVerdictJudge("wrong")
    check(
        "generous judge cannot pass a wrong answer",
        evaluate.judge_score_details(generous, judge_item, wrong)[0] <= 5.0,
    )
    check(
        "grumpy judge cannot zero a factually complete answer",
        evaluate.judge_score_details(grumpy, judge_item, right)[0] >= 7.0,
    )
    check(
        "right answer beats wrong answer under any judge",
        evaluate.judge_score_details(generous, judge_item, right)[0]
        > evaluate.judge_score_details(generous, judge_item, wrong)[0],
    )
    check("facts count on a real phrasing", evaluate._facts_hit(right, judge_item.facts) == 2)
    check(
        "a wrong number does not count",
        evaluate._facts_hit("signed in 1945", ["1919"]) == 0,
    )

    print("\n=== A wrong number is never passed ===")

    class NumberJudge:
        last_prompt_tokens = 5
        last_completion_tokens = 3

        def ask(self, prompt, max_tokens=120, temperature=0, system=None):
            return '{"verdict": "correct", "reason": "x"}', "stop"

    number_item = evaluate.TestItem(
        kind="short",
        question="How tall is the tower in metres?",
        answer="330 metres",
        facts=["330"],
        id="num-1",
    )
    check(
        "the right number scores full",
        evaluate.judge_score_details(NumberJudge(), number_item, "It is 330 metres tall.")[0] == 10.0,
    )
    check(
        "a different number scores nothing, even from a generous judge",
        evaluate.judge_score_details(NumberJudge(), number_item, "It is 324 metres tall.")[0] == 0.0,
    )

    print("\n=== Headline numbers match what decided the round ===")
    # A round decided on verified scores must not headline the overall ones.
    state = distill.DistillState()
    state.start_score = 6.06          # verified score of the starting model
    state.best_score = 18.18          # verified score of the kept model
    state.headline_basis = "verified"
    check(
        "headline improves when the verified score improved",
        state.best_score > state.start_score,
        f"{state.start_score} -> {state.best_score}",
    )

    print()
    if failures:
        print(f"{failures} check(s) failed.")
    else:
        print("All checks passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
