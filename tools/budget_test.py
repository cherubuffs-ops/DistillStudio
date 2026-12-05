"""
Prove generation stops before a $0.05 cap, using a fake teacher.

Run:  .venv\\Scripts\\python.exe tools\\budget_test.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distillstudio import data_gen  # noqa: E402
from distillstudio.budget import SpendLedger  # noqa: E402

PASS, FAIL = "[ok]", "[FAIL]"
failures = 0


def check(label: str, condition: bool, detail: str = "") -> None:
    global failures
    if condition:
        print(f"{PASS} {label}" + (f"  ({detail})" if detail else ""))
    else:
        failures += 1
        print(f"{FAIL} {label}" + (f"  ({detail})" if detail else ""))


class MeteredTeacher:
    def __init__(self) -> None:
        self.calls = 0

    def ask_full(self, prompt, max_tokens=1600, temperature=0.8, system=None):
        self.calls += 1
        if "Plan a curriculum" in prompt:
            body = {
                "subtopics": [
                    {"title": "Linear equations", "focus": "Solve for x."},
                    {"title": "Slopes", "focus": "Rise over run."},
                    {"title": "Word problems", "focus": "Turn a sentence into an equation."},
                ]
            }
        else:
            body = {
                "pairs": [
                    {
                        "q": "What does a slope of 2 mean?",
                        "reasoning": "1. Slope is rise over run. 2. A slope of 2 rises two units for each unit across. 3. The line gets steeper as the number grows.",
                        "a": "The line rises two units for every one unit it runs.",
                    }
                ]
            }
        return data_gen.TeacherReply(json.dumps(body), "stop", prompt_tokens=100, completion_tokens=100)


def main() -> int:
    table = {"metered": (20.0, 20.0), "local": (0.0, 0.0)}
    ledger = SpendLedger(0.05, "metered-teacher", table=table)
    teacher = MeteredTeacher()
    with tempfile.TemporaryDirectory() as td:
        result = data_gen.generate_topic_pairs(
            teacher,
            "algebra drill",
            target_pairs=12,
            reference_chunks=[],
            out_root=Path(td),
            pairs_per_call=4,
            subtopic_count=3,
            budget=ledger,
        )
    print(result.message)
    print(f"calls={teacher.calls} spent={ledger.spent:.4f} tokens={ledger.prompt_tokens}+{ledger.completion_tokens}")
    check("stopped by the cap", "cap" in result.message.lower())
    check("spent stays under $0.05", ledger.spent <= 0.05 + 1e-9, f"{ledger.spent:.4f}")
    check("did not finish every subtopic", teacher.calls < 4, str(teacher.calls))
    estimate = ledger.preflight(4)
    print(f"preflight for 4 calls: ${estimate:.4f}")
    check("preflight is above the cap", estimate > 0.05, f"{estimate:.4f}")

    free = SpendLedger(2.0, "qwen/qwen3.5-9b", table=table)
    check("local model estimates $0", free.preflight(10) == 0.0, str(free.preflight(10)))

    print("\n=== An unknown cloud model is never free ===")
    unknown = SpendLedger(1.0, "deepseek-chat", table=table)
    check("unknown model is flagged unpriced", unknown.unpriced is True)
    check("unknown model refuses to spend", unknown.allow("hello", 100) is False)
    check("local name stays free", SpendLedger(1.0, "local", table=table).unpriced is False)
    check(
        "unknown model name is not in the price table",
        SpendLedger(1.0, "grok-4", table=table).unpriced is True,
    )

    print("\n=== A short model ID never steals a longer one ===")
    from distillstudio import budget as _budget

    builtin = _budget.DEFAULT_PRICE_TABLE
    check(
        "gpt-4o keeps its own price",
        _budget.rates_for("gpt-4o", builtin) == (2.50, 10.00),
        str(_budget.rates_for("gpt-4o", builtin)),
    )
    check(
        "gpt-4o-mini is not billed at gpt-4o's price",
        _budget.rates_for("gpt-4o-mini", builtin) == (0.15, 0.60),
        str(_budget.rates_for("gpt-4o-mini", builtin)),
    )
    check(
        "kimi-k3.1-pro is not billed at kimi-k3's price",
        _budget.rates_for("kimi-k3.1-pro", builtin) == (2.00, 10.00),
        str(_budget.rates_for("kimi-k3.1-pro", builtin)),
    )
    check(
        "a provider prefix still matches the model",
        _budget.rates_for("openai/gpt-4o-mini", builtin) == (0.15, 0.60),
        str(_budget.rates_for("openai/gpt-4o-mini", builtin)),
    )
    check(
        "the retired deepseek-chat is not priced",
        _budget.rates_for("deepseek-chat", builtin) is None,
        str(_budget.rates_for("deepseek-chat", builtin)),
    )
    check(
        "the current deepseek-flash is priced",
        _budget.rates_for("deepseek-flash", builtin) == (0.30, 1.20),
        str(_budget.rates_for("deepseek-flash", builtin)),
    )

    print("\n=== An old untouched default updates; an edited row is kept ===")
    old_defaults = {
        "gpt-4o-mini": {"prompt": 0.15, "completion": 0.60},
        "gpt-4o": {"prompt": 2.50, "completion": 10.00},
        "claude-3-5-haiku": {"prompt": 0.80, "completion": 4.00},
    }
    merged = _budget.merge_price_table(old_defaults)
    check("new models appear", "gpt-6.2-sol" in merged)
    check(
        "a removed model left at its old default is dropped",
        "claude-3-5-haiku" not in merged,
        "claude-3-5-haiku" in merged and "present" or "absent",
    )
    edited = dict(old_defaults)
    edited["gpt-4o"] = {"prompt": 1.11, "completion": 2.22}
    kept = _budget.merge_price_table(edited)
    check(
        "a user-edited price survives the update",
        kept["gpt-4o"] == (1.11, 2.22),
        str(kept["gpt-4o"]),
    )

    print()
    if failures:
        print(f"{failures} check(s) failed.")
    else:
        print("All checks passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
