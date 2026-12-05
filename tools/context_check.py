"""
Check that the teacher's context window can hold the biggest call the app makes.

Run:  .venv\\Scripts\\python.exe tools\\context_check.py

No GPU and no teacher needed. It compares the measured prompt and reply sizes with
the context window the app asks LM Studio to load.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distillstudio import curriculum, evaluate, models_io  # noqa: E402

PASS, FAIL = "[ok]", "[FAIL]"
failures = 0

# Measured with a real Qwen tokenizer, not estimated from character counts.
BIGGEST_PROMPT_TOKENS = 1000
BIGGEST_MEASURED_REPLY_TOKENS = 1979


def check(label: str, condition: bool, detail: str = "") -> None:
    global failures
    if condition:
        print(f"{PASS} {label}" + (f"  ({detail})" if detail else ""))
    else:
        failures += 1
        print(f"{FAIL} {label}" + (f"  ({detail})" if detail else ""))


def main() -> int:
    ctx = models_io.TEACHER_CONTEXT_TOKENS
    reply = models_io.MAX_TEACHER_REPLY_TOKENS
    print(f"context the app asks for : {ctx} tokens")
    print(f"largest reply it asks for: {reply} tokens")
    print(f"biggest prompt measured  : {BIGGEST_PROMPT_TOKENS} tokens")
    print(f"biggest reply measured   : {BIGGEST_MEASURED_REPLY_TOKENS} tokens")
    print()

    check("context is at least 4096", ctx >= 4096, str(ctx))
    check(
        "a full-size prompt plus a full-size reply fits",
        BIGGEST_PROMPT_TOKENS + reply <= ctx,
        f"{BIGGEST_PROMPT_TOKENS} + {reply} vs {ctx}",
    )
    check(
        "the largest reply actually measured fits",
        BIGGEST_PROMPT_TOKENS + BIGGEST_MEASURED_REPLY_TOKENS <= ctx,
        f"{BIGGEST_PROMPT_TOKENS} + {BIGGEST_MEASURED_REPLY_TOKENS} vs {ctx}",
    )

    # Guard the number in the README and the number in the code from drifting apart.
    readme = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
    check("README tells the user 4096", str(ctx) in readme, f"looking for {ctx}")
    check(
        "README does not still say 8K",
        "8K tokens" not in readme and "8k tokens" not in readme,
        "stale 8K instruction",
    )
    check(
        "README quotes the reply cap the code uses",
        f"{reply:,}" in readme,
        f"looking for {reply:,}",
    )

    # The prompt builders must not be able to exceed the measured worst case wildly.
    ref = "An orbit is an ellipse with the central body at one focus. " * 27
    avoid = [f"Why does raising apoapsis change the orbital period {i}?" for i in range(20)]
    prompt = curriculum.pair_prompt(
        "Kerbal Space Program orbital mechanics", "Delta-V budgeting", "Planning a burn",
        6, ref[:1800], avoid,
    )
    check(
        "the biggest prompt builder stays near the measured size",
        len(prompt) < 5000,
        f"{len(prompt)} chars",
    )

    grounding = evaluate.GROUND_PROMPT.replace("{q}", "Explain a Hohmann transfer.").replace(
        "{evidence}", ref[:2600]
    )
    check("the grounding prompt stays near the measured size", len(grounding) < 5000, f"{len(grounding)} chars")

    print()
    if failures:
        print(f"{failures} check(s) failed.")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
