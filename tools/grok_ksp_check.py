"""
A real paid run: Grok 4.5 as teacher, a small student on KSP, under a dollar cap.

Run:  .venv\\Scripts\\python.exe tools\\grok_ksp_check.py

The API key is read from the settings file, never from this script and never
printed.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distillstudio import budget, config, distill, evaluate  # noqa: E402
from distillstudio.data_gen import Teacher  # noqa: E402

TOPIC = "Kerbal Space Program orbital mechanics"
STUDENT_REPO = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
CAP = 0.50


def main() -> int:
    saved = config.load_settings()
    key = saved.get("coach_api_key") or ""
    if not key:
        print("No API key in settings. Save one in Settings first.")
        return 1
    if not budget.is_priced("grok-4.5"):
        print("grok-4.5 has no price row. Add it in Settings first.")
        return 1

    teacher = Teacher("https://api.x.ai/v1", "grok-4.5", key, timeout=300)
    print(f"teacher        : grok-4.5 at {teacher.base_url}")
    print(f"student        : {STUDENT_REPO}")
    print(f"cap            : ${CAP:.2f}")

    ledger = budget.SpendLedger(CAP, "grok-4.5")
    estimate = ledger.preflight(60, prompt_tokens=1200, completion_tokens=600)
    print(f"preflight guess: ${estimate:.4f} for about 60 calls")
    print()

    cfg = distill.RoundConfig(
        topic=TOPIC,
        rounds=1,
        pairs_target=18,
        base_model="TinyLlama-1.1B-Chat-v1.0",
        base_repo=STUDENT_REPO,
        base_params_b=1.1,
        spend_cap_usd=CAP,
        skip_review=True,
    )

    started = time.time()
    job = distill.DistillJob()
    job.start(cfg, teacher, [], "grok-4.5")
    last = ""
    while job.running:
        if job.state.message != last:
            print("  ", job.state.message[:150], flush=True)
            last = job.state.message
        time.sleep(5)

    state = job.state
    report = evaluate.load_topic_test(TOPIC)
    print()
    print("==== REPORT ====")
    print("status      :", state.message[:160])
    print("questions   :", state.pairs_made)
    print("spent       : $%.4f of $%.2f" % (state.spent_usd, CAP))
    print("verified    :", state.verified_n, "questions")
    print("unverified  :", state.unverified_n, "questions")
    print("general     : %.1f" % state.general_score)
    print("minutes     : %.1f" % ((time.time() - started) / 60))
    for row in state.history:
        print("round %s: %s -> %s kept=%s" % (row["round"], row["before"], row["score"], row["kept"]))
    print("model saved :", state.model_name or "(none kept)")
    print("test items  :", len(report))
    if state.stopped_reason:
        print("stopped     :", state.stopped_reason[-500:])
    print()
    for item in [i for i in report if i.group == "topic"][:4]:
        print(f"[{item.label}] {item.question[:80]}")
        print(f"    key: {item.answer[:90]}")
    return 0 if state.pairs_made and not state.stopped_reason else 1


if __name__ == "__main__":
    raise SystemExit(main())
