"""
Check that starting a run cannot inherit the previous run's state, that Stop
actually stops, and that a cloud teacher is never described as a local one.

Three bugs this guards, all seen at once:

1. `_job()` created one DistillJob and reused it forever. A finished run kept its
   state (topic, scores, stages, graded rows), so starting a new topic showed the
   old run's numbers and there was no way to start another without restarting the
   server.
2. Stop did nothing during scoring. `_score` answers every quiz question and then
   grades every one, up to 40 teacher calls; the stop flag was only checked
   between stages, so the screen appeared hung and a new run stayed blocked.
3. "Test teacher" with a cloud model said "LM Studio is running but no model is
   loaded", and its slow-teacher tip said to change the context in LM Studio.

Run:  .venv\\Scripts\\python.exe tools\\run_isolation_check.py
"""

from __future__ import annotations

import inspect
import re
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
    print(" DistillStudio - run isolation, stop, and teacher wording")
    print("=" * 62)

    from distillstudio import distill, evaluate

    # ---- 1. a new job never carries the old run's state ------------------
    old = distill.DistillJob()
    old.state = distill.DistillState(
        topic="AMD AM5 CPUs", running=False, complete=True, best_score=25.1,
        general_score=67.0, stages=["Round 1: scoring new model"],
        history=[{"round": 1, "score": 25.1}], pairs_made=204,
    )
    new = distill.DistillJob()
    check("a fresh job has no topic", new.state.topic == "", repr(new.state.topic))
    check("a fresh job has no score", new.state.best_score == 0.0, str(new.state.best_score))
    check("a fresh job has no stages", new.state.stages == [], str(new.state.stages))
    check("a fresh job has no history", new.state.history == [], str(new.state.history))
    check("a fresh job has made no questions", new.state.pairs_made == 0, str(new.state.pairs_made))

    # The server must actually ask for a fresh job rather than reusing a done one.
    main_py = (ROOT / "server" / "main.py").read_text(encoding="utf-8")
    check(
        "the server creates a fresh job for each run",
        "_job(fresh=True)" in main_py,
        "server/main.py",
    )
    check(
        "_job takes a fresh flag",
        re.search(r"def _job\(fresh: bool = False\)", main_py) is not None,
        "server/main.py",
    )

    # ---- 1b. a different topic is never treated as a resume --------------
    saved = {"topic": "AMD AM5 CPUs", "run_id": "abc123", "complete": False}
    planned = distill.plan_run(saved, "the Roman Republic", resume=True)
    check(
        "a different topic does not resume the old run",
        planned["resumed"] is False and planned["run_id"] != "abc123",
        str(planned["run_id"]),
    )
    check(
        "a different topic starts with no carried score",
        planned["best_score"] == 0.0 and planned["history"] == [],
        f"{planned['best_score']} {planned['history']}",
    )
    same = distill.plan_run(saved, "AMD AM5 CPUs", resume=True)
    check("the same unfinished topic does resume", same["resumed"] is True, str(same["run_id"]))

    # ---- 2. Stop is honoured inside the long loops ----------------------
    score_src = inspect.getsource(distill.DistillJob._score)
    check(
        "the answering loop checks the stop flag",
        "_stop.is_set()" in score_src,
        "DistillJob._score",
    )
    check(
        "grading is given the stop flag",
        "should_stop=self._stop.is_set" in score_src,
        "DistillJob._score",
    )

    grading = inspect.signature(evaluate.score_answers).parameters
    check("score_answers accepts should_stop", "should_stop" in grading, str(list(grading)))

    # Writing and checking the quiz are also long loops. Stop was pressed while
    # "Checking the quiz against your sources" and did nothing for minutes.
    for name, fn in (
        ("ensure_topic_test", evaluate.ensure_topic_test),
        ("ground_quiz", evaluate.ground_quiz),
        ("answer_key_check", evaluate.answer_key_check),
    ):
        params = inspect.signature(fn).parameters
        check(f"{name} accepts should_stop", "should_stop" in params, str(list(params)))
        body = inspect.getsource(fn)
        check(f"{name} checks the stop flag", "should_stop()" in body, name)

    # A stop set before a run begins must end it before any round is started.
    run_src = inspect.getsource(distill.DistillJob._run)
    check(
        "the quiz stage ends the run when stopped",
        "Stopped by the user." in run_src and "st.complete = True" in run_src,
        "DistillJob._run",
    )
    check(
        "grounding is given the stop flag",
        "should_stop=self._stop.is_set" in run_src,
        "DistillJob._run",
    )

    # Prove it: a stop flag that is already set must grade nothing at all.
    calls: list[int] = []

    class NeverAsked:
        last_prompt_tokens = 0
        last_completion_tokens = 0

        def ask(self, *_a, **_k):  # noqa: D401 - test double
            calls.append(1)
            return '{"verdict": "correct"}', "stop"

    items = [
        evaluate.TestItem(kind="long", question=f"q{i}", answer="a", id=f"i{i}",
                          group="topic", method="judge")
        for i in range(20)
    ]
    report = evaluate.score_answers(
        items, ["a"] * 20, NeverAsked(), should_stop=lambda: True
    )
    check("a set stop flag grades nothing", not calls, f"{len(calls)} teacher call(s)")
    check("a stopped grade returns an empty report", report.topic_n == 0, str(report.topic_n))

    # And a run that is NOT stopped still grades everything.
    calls.clear()
    report = evaluate.score_answers(
        items, ["a"] * 20, NeverAsked(), should_stop=lambda: False
    )
    check("a run that is not stopped grades every answer", len(calls) == 20, f"{len(calls)} calls")
    check("an unstopped run still reports a score", report.topic_n == 20, str(report.topic_n))

    # ---- 3. a cloud teacher is never described as local -----------------
    server = main_py
    check(
        "the no-model message is only shown for a local teacher",
        "if local:" in server and "That cloud teacher answered but listed no models" in server,
        "test_teacher",
    )
    check(
        "the cloud no-model message does not mention LM Studio",
        "cloud teacher answered but listed no models. Type the model" in server,
        "test_teacher",
    )
    check(
        "the slow-teacher tip is split by local vs cloud",
        "for a cloud model" in server,
        "test_teacher",
    )
    check(
        "the empty-reply message does not say the model is 'loaded'",
        "is loaded but returned an empty reply" not in server,
        "test_teacher",
    )

    # Live check of the real helper, both ways.
    from server.main import friendly_teacher_error

    class Boom(Exception):
        def __init__(self, text, body=None):
            super().__init__(text)
            self.body = body

    key_error = Boom("Error code: 400", {"error": "Incorrect API key provided. Get one at https://console.x.ai"})
    msg = friendly_teacher_error(key_error, "https://api.x.ai/v1")
    check("a bad cloud key is named as a bad key", "rejected the API key" in msg, msg)
    check("a bad cloud key is not blamed on LM Studio", "LM Studio" not in msg, msg)

    conn = Boom("Connection error.")
    msg_local = friendly_teacher_error(conn, "http://127.0.0.1:1234/v1")
    msg_cloud = friendly_teacher_error(conn, "https://api.example.com/v1")
    check("a local connection error mentions LM Studio", "LM Studio" in msg_local, msg_local)
    check("a cloud connection error does not mention LM Studio", "LM Studio" not in msg_cloud, msg_cloud)
    check("a cloud connection error mentions the internet", "internet" in msg_cloud, msg_cloud)

    other = Boom("Error code: 400", {"error": "Something unusual happened"})
    msg_other = friendly_teacher_error(other, "https://api.example.com/v1")
    check(
        "an unexplained cloud error shows the provider's own words",
        "Something unusual happened" in msg_other,
        msg_other,
    )

    # ---- a deleted run must stay deleted, and a stop is not "done" -------
    from distillstudio import runs

    rid = "test-" + str(int(__import__("time").time())) + "-del"
    runs.save({
        "id": rid, "topic": "delete guard topic", "status": "done",
        "started": "2026-01-01 00:00:00", "student": "x",
    })
    check("a saved run appears in the listing",
          any(r.get("id") == rid for r in runs.listing()), rid)

    runs.delete(rid)
    check("delete removes the index row",
          not any(r.get("id") == rid for r in runs.listing()), rid)
    check("delete removes the folder too",
          not (runs.RUNS_DIR / rid).exists(),
          "the folder used to be left behind, so a live job could rewrite it")

    # Saving it again must not resurrect it by accident from a stale record,
    # but the delete API itself must never re-add what it removed.
    check("delete reports success", runs.delete(rid) is True, "idempotent")

    # Status: a stopped run must not be filed as done.
    stopped_record = {"id": rid + "-s", "topic": "stopped topic", "status": "stopped",
                      "started": "2026-01-01 00:00:01", "student": "x"}
    runs.save(stopped_record)
    loaded = runs.load(rid + "-s") or {}
    check("a stopped run is stored as stopped", loaded.get("status") == "stopped", str(loaded.get("status")))
    runs.delete(rid + "-s")

    check(
        "_save_record asks the stop flag, not only stopped_reason",
        "self._stop.is_set() or st.stopped_reason" in inspect.getsource(distill.DistillJob._save_record),
        "DistillJob._save_record",
    )
    check(
        "the server exposes stop_requested",
        hasattr(distill.DistillJob, "stop_requested"),
        "DistillJob.stop_requested",
    )

    print()
    if failures:
        print(f"{failures} check(s) failed.")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
