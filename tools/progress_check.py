"""
Check that a long step tells the user it is still working.

The complaint this guards: the screen sat on "Preference rounds" for minutes
with no way to tell work from a hang. Preference rounds are three long steps
(letting the student answer, having the teacher compare, then a short training
pass) and none of them reported anything.

Run:  .venv\\Scripts\\python.exe tools\\progress_check.py
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from distillstudio import distill, evaluate, gpu  # noqa: E402

PASS, FAIL = "[ok]", "[FAIL]"
failures = 0


def check(label: str, condition: bool, detail: str = "") -> None:
    global failures
    if condition:
        print(f"{PASS} {label}" + (f"  ({detail})" if detail else ""))
    else:
        failures += 1
        print(f"{FAIL} {label}" + (f"  ({detail})" if detail else ""))


def main() -> int:
    print("=" * 62)
    print(" DistillStudio - progress reporting")
    print("=" * 62)

    # ---- scoring reports each graded answer -------------------------------
    calls: list[tuple[int, int]] = []

    class OneWord:
        """Stands in for a teacher: always marks the reply correct."""

        last_prompt_tokens = 0
        last_completion_tokens = 0

        def ask(self, *_a, **_k):  # noqa: D401 - test double
            return '{"verdict": "correct"}', "stop"

    items = [
        evaluate.TestItem(
            kind="long", question=f"q{i}", answer="a", book="", id=f"id{i}",
            group="topic", method="judge",
        )
        for i in range(5)
    ]
    evaluate.score_answers(
        items, ["a"] * 5, OneWord(), on_progress=lambda done, total: calls.append((done, total))
    )
    check(
        "grading reports after every answer",
        calls == [(1, 5), (2, 5), (3, 5), (4, 5), (5, 5)],
        str(calls),
    )

    # ---- a broken callback must not break scoring -------------------------
    def _boom(_done, _total):
        raise RuntimeError("callback exploded")

    try:
        report = evaluate.score_answers(items, ["a"] * 5, OneWord(), on_progress=_boom)
        ok = report.topic_n == 5
    except Exception as exc:  # noqa: BLE001
        ok, report = False, exc
    check("a failing progress callback does not break scoring", bool(ok), str(report))

    # ---- the state carries the counters, and they reset ------------------
    state = distill.DistillState()
    check(
        "run state has progress fields",
        hasattr(state, "progress_done") and hasattr(state, "progress_total"),
        "progress_done / progress_total",
    )
    job = object.__new__(distill.DistillJob) if hasattr(distill, "DistillJob") else None
    if job is not None:
        job.state = state
        state.phase = "Round 1: scoring the new model"
        job._set_progress(42, 204, "answers")
        check(
            "the message shows a live count",
            state.message == "Round 1: scoring the new model · 42 of 204 answers",
            state.message,
        )
        job._clear_progress()
        check(
            "clearing progress restores the plain phase name",
            state.message == "Round 1: scoring the new model" and state.progress_total == 0,
            state.message,
        )

    # ---- the preference stage must narrate its sub-steps -----------------
    source = inspect.getsource(distill.DistillJob._preferences)
    for phrase, what in [
        ("letting the student answer", "student sampling"),
        ("which answers are better", "teacher ranking"),
        ("preference stage was skipped", "a skip says why"),
    ]:
        check(f"preference stage reports {what}", phrase in source, phrase)

    # ---- progress lines must not flood the stage timeline ----------------
    save_src = inspect.getsource(distill.DistillJob._save_record)
    check(
        "progress lines are kept out of the stage timeline",
        "progress_total" in save_src,
        "the guard reads progress_total",
    )

    # ---- the page renders a counter and a real bar ----------------------
    app_js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    check("the page reads progress_done", "progress_done" in app_js, "app.js")
    check("the page shows a done-of-total counter", "progress-count" in app_js, "app.js")
    check(
        "the bar uses the real count when there is one",
        "done / total" in app_js,
        "app.js",
    )
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    check("the counter element exists in the page", 'id="progress-count"' in html, "index.html")
    check(
        "the server sends the counters",
        "progress_done" in (ROOT / "server" / "main.py").read_text(encoding="utf-8"),
        "server/main.py",
    )

    # ---- every real message must resolve to a named stage ----------------
    # A run that reports counts used to fall back to a generic "Working",
    # which is exactly the "it just sits there" complaint.
    import re

    block = app_js[app_js.index("const STAGE_LABELS"):app_js.index("function renderProgress")]
    pairs = re.findall(r'\[/(.+?)/i,\s*"([^"]+)"\]', block)

    def label_for(message: str) -> str:
        text = re.sub(r"\s*·\s*\d+ of \d+ \S+.*$", "", message)
        for pattern, label in pairs:
            if re.search(pattern, text, re.I):
                return label
        return "Working"

    wanted = {
        "Round 1: scoring the new model · 42 of 204 answers": "Scoring the new model",
        "Round 1: scoring the starting model · 7 of 204 answers": "Scoring the starting model",
        "Round 1: scoring the preference model · 12 of 204 graded": "Scoring the new model",
        "Round 1: letting the student answer for the preference pairs · 7 of 40 questions sampled":
            "Letting the student answer",
        "Round 1: asking the teacher which answers are better · 22 of 40 answers compared":
            "Comparing student answers",
        "Round 1: 42 of 204 questions · writing Delta-V budgeting": "Writing questions",
    }
    for message, expected in wanted.items():
        got = label_for(message)
        check(f'shows "{expected}" for a live message', got == expected, f"got {got}")

    # ---- the run's own record must remember the teacher kind -------------
    record_src = inspect.getsource(distill.DistillJob.start)
    check(
        "the run record stores whether its teacher is local",
        "teacher_is_local" in record_src,
        "DistillJob.start",
    )
    main_py = (ROOT / "server" / "main.py").read_text(encoding="utf-8")
    check(
        "the server restores the teacher kind after a restart",
        "_sync_teacher_kind" in main_py,
        "server/main.py",
    )
    check(
        "both the polled endpoint and the live stream restore it",
        main_py.count("_sync_teacher_kind()") >= 2,
        f"{main_py.count('_sync_teacher_kind()')} call sites",
    )

    print()
    if failures:
        print(f"{failures} check(s) failed.")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
