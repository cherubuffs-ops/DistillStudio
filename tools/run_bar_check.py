"""
Check the always-visible run bar and the pause control.

The complaint this guards: a run was in progress but the New run form looked idle.
Pressing Start just said "A run is already going" and gave no way to see, pause, or
abort it. So the bar has to exist on every screen, name the run, show a percentage,
and offer Pause/Resume and Abort.

Run:  .venv\\Scripts\\python.exe tools/run_bar_check.py
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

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
    print(" DistillStudio - run bar and pause")
    print("=" * 62)

    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    css = (ROOT / "web" / "style.css").read_text(encoding="utf-8")
    server = (ROOT / "server" / "main.py").read_text(encoding="utf-8")

    # ---- the bar exists, in the page, under the header -------------------
    check("the page has a run bar", 'id="runbar"' in html, "index.html")
    for part in ("runbar-topic", "runbar-msg", "runbar-meter", "runbar-pct",
                 "runbar-pause", "runbar-stop", "runbar-open"):
        check(f"the bar has {part}", f'id="{part}"' in html, part)
    check("the bar starts hidden", 'class="runbar" id="runbar" hidden' in html,
          "so it does not show when nothing is running")
    check(
        "the bar sits outside the New run view, so it shows on every screen",
        html.index('id="runbar"') < html.index('id="view-new"'),
        "it is in the header area, not inside a screen",
    )

    # ---- it is wired to the live stream ----------------------------------
    check("the bar is rendered from the live events", "renderRunBar(run)" in js,
          "events.onmessage")
    check("the bar is shown immediately on load, not only on the first tick",
          'fetch("/api/runs/current")' in js, "boot")
    check("a paused run says so", "Paused" in js, "app.js")
    check("Abort calls the stop endpoint", "/api/runs/stop" in js, "app.js")
    check("Pause calls the pause and resume endpoints",
          "/api/runs/pause" in js and "/api/runs/resume" in js, "app.js")
    check("the bar can open the run screen", 'showScreen("progress")' in js, "app.js")

    # ---- the refusal names the run instead of being a dead end -----------
    check(
        "a refused Start names the run that is going",
        "is already going" in js and "currentRun.topic" in js,
        "start-msg",
    )

    # ---- styling ---------------------------------------------------------
    check("the bar is sticky under the header", "position: sticky" in css, "style.css")
    check("the bar has its own progress meter", ".runbar-meter" in css, "style.css")
    check("a paused dot looks different", ".runbar-dot.paused" in css, "style.css")

    # ---- pause is real, cooperative work in the job ----------------------
    from distillstudio import distill, evaluate

    job = distill.DistillJob()
    check("a new job is not paused", job.paused is False, str(job.paused))
    job.pause()
    check("pause sets the flag", job.paused is True, str(job.paused))
    check("pause says so on the state", job.state.paused is True, job.state.message)
    job.resume()
    check("resume clears the flag", job.paused is False, str(job.paused))
    check("resume clears the state flag", job.state.paused is False, str(job.state.paused))

    # Stopping a paused run must not leave the worker parked forever.
    job.pause()
    job.stop()
    check("stop clears a pause, so the worker cannot stay parked",
          job.paused is False, str(job.paused))
    check("a stopped paused run reports the stop", job.stop_requested is True, "stop flag")

    # ---- the long loops actually call it ---------------------------------
    score_src = inspect.getsource(distill.DistillJob._score)
    check("answering pauses between questions", "_wait_if_paused()" in score_src,
          "DistillJob._score")
    check("grading is given the pause hook", "should_pause=" in score_src,
          "DistillJob._score")
    grading = inspect.signature(evaluate.score_answers).parameters
    check("score_answers accepts should_pause", "should_pause" in grading, str(list(grading)))

    # Every long loop must respect pause, not just the two obvious ones. This was
    # a real miss: pausing during source grounding kept spending teacher calls
    # behind the user's back, then the run sat at Idle.
    for name, fn in (
        ("score_answers", evaluate.score_answers),
        ("ground_quiz", evaluate.ground_quiz),
        ("answer_key_check", evaluate.answer_key_check),
        ("ensure_topic_test", evaluate.ensure_topic_test),
    ):
        params = inspect.signature(fn).parameters
        check(f"{name} accepts should_pause", "should_pause" in params, str(list(params)))
        check(f"{name} calls the pause hook", "should_pause()" in inspect.getsource(fn), name)

    run_src = inspect.getsource(distill.DistillJob._run)
    check(
        "grounding is given the pause hook",
        run_src.count("should_pause=self._wait_if_paused") >= 3,
        f"{run_src.count('should_pause=self._wait_if_paused')} call sites",
    )
    check(
        "resume restores the live count, not a stale phase",
        "progress_done" in inspect.getsource(distill.DistillJob.resume),
        "DistillJob.resume",
    )

    # ---- the server exposes it -------------------------------------------
    check("the server has a pause endpoint", '"/api/runs/pause"' in server, "main.py")
    check("the server has a resume endpoint", '"/api/runs/resume"' in server, "main.py")
    check("the run payload carries paused", '"paused":' in server, "main.py")
    check("the run payload carries a percentage", '"percent":' in server, "main.py")
    check("the percentage is computed once, in one place",
          "def _run_percent" in server, "so the bar and the run screen cannot disagree")

    from server.main import _run_percent

    check("a fresh run is near the start", _run_percent(1, 2, 0, 0, "running") <= 40,
          str(_run_percent(1, 2, 0, 0, "running")))
    check("halfway through the answers is partway through round 1",
          15 <= _run_percent(1, 2, 20, 40, "running") <= 30,
          str(_run_percent(1, 2, 20, 40, "running")))
    check("a finished run is 100%", _run_percent(2, 2, 0, 0, "done") == 100,
          str(_run_percent(2, 2, 0, 0, "done")))
    check("the last round with full counts is 100%",
          _run_percent(2, 2, 40, 40, "running") == 100,
          str(_run_percent(2, 2, 40, 40, "running")))

    print()
    if failures:
        print(f"{failures} check(s) failed.")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
