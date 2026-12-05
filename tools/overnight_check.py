"""
One full overnight run through the new UI, start to morning results.

Uses the real distill job: teacher writes questions, quiz is built, the student
scores, trains, and scores again. Prints the report at the end.

Run:  .venv\\Scripts\\python.exe tools\\overnight_check.py [topic] [student] [cap]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distillstudio import data_gen, distill, evaluate, models_io, model  # noqa: E402

TOPIC = sys.argv[1] if len(sys.argv) > 1 else "the Byzantine Empire"
STUDENT = sys.argv[2] if len(sys.argv) > 2 else "Qwen2.5-1.5B-Instruct"
CAP = float(sys.argv[3]) if len(sys.argv) > 3 else 0.50
TEACHER_MODEL = "qwen/qwen3.5-9b"


def main() -> int:
    started = time.time()
    status = models_io.load_local_teacher(TEACHER_MODEL)
    print("teacher load:", status[0], flush=True)
    if not status[0]:
        print(status[1])
        return 1

    teacher = data_gen.Teacher("http://127.0.0.1:1234/v1", TEACHER_MODEL, "local")
    cfg = distill.RoundConfig(
        topic=TOPIC,
        rounds=1,
        pairs_target=120,
        base_model=STUDENT,
        spend_cap_usd=CAP,
    )
    job = distill.DistillJob()
    job.start(cfg, teacher, [], TEACHER_MODEL)
    last = ""
    while job.running:
        state = job.state
        if state.message != last:
            print(f"  {state.message}", flush=True)
            last = state.message
        time.sleep(5)

    state = job.state
    print()
    print("==== REPORT ====")
    print(f"topic: {TOPIC}")
    print(f"student: {STUDENT}")
    print(f"status: {state.message}")
    print(f"rounds kept: {state.kept_rounds} of {state.total_rounds}")
    print(f"pairs: {state.pairs_made}")
    print(f"spent_usd: {state.spent_usd:.4f} of cap {CAP:.2f}")
    print(f"best_score: {state.best_score:.2f}")
    print(f"general_score: {state.general_score:.2f}")
    print(f"best_adapter: {state.best_adapter or '(none kept)'}")
    print(f"minutes: {(time.time() - started) / 60:.1f}")

    if state.stopped_reason:
        print("stopped_reason:")
        print(state.stopped_reason[-800:])

    if state.before_vs_after:
        print()
        print("==== THREE SIDE BY SIDE ====")
        shown = 0
        seen = set()
        for row in state.before_vs_after:
            if row["when"] != "before" or row["q"] in seen:
                continue
            seen.add(row["q"])
            after = next(
                (r for r in state.before_vs_after if r["when"] == "after" and r["q"] == row["q"]),
                None,
            )
            print(f"Q: {row['q']}")
            print(f"  before: {row['a'][:220]}")
            if after:
                print(f"  after:  {after['a'][:220]}")
            print(f"  reference: {row.get('expected', '')[:160]}")
            print()
            shown += 1
            if shown >= 3:
                break

    report = {
        "topic": TOPIC,
        "student": STUDENT,
        "status": state.message,
        "kept_rounds": state.kept_rounds,
        "pairs": state.pairs_made,
        "spent_usd": state.spent_usd,
        "cap_usd": CAP,
        "best_score": state.best_score,
        "general_score": state.general_score,
        "best_adapter": state.best_adapter,
        "minutes": round((time.time() - started) / 60, 1),
        "history": state.history,
    }
    out = Path("data") / "distill" / "overnight_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"report: {out}")

    ok = state.pairs_made > 0 and state.best_score > 0 and not state.stopped_reason
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
