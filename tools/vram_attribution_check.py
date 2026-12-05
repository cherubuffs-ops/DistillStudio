"""
Check that the video-memory panel blames the right thing.

The bug this guards: a run whose teacher is a cloud API showed 6.10 GB as
"Teacher - on the card now", because the panel treated any model left open in
LM Studio as this run's teacher. The memory was real; the label was wrong and
made a cloud run look like it was secretly using a local model.

Run:  .venv\\Scripts\\python.exe tools\\vram_attribution_check.py

No GPU and no LM Studio needed: the per-side figures are injected directly.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distillstudio import gpu  # noqa: E402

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
    print(" DistillStudio - video memory attribution")
    print("=" * 62)

    # Pretend the card has 15.92 GB in use-ish, so the whole calculation runs
    # without touching a driver.
    gpu._device_used_gb = lambda: (9.98, 15.92)  # type: ignore[assignment]
    gpu.LAST_STUDENT_GB = 0.0
    gpu.LAST_TEACHER_GB = 0.0

    # A model sitting in LM Studio, left over from something else.
    import distillstudio.models_io as models_io

    models_io.loaded_local_models = lambda: ["qwen/qwen3.5-9b"]  # type: ignore[assignment]
    models_io.teacher_resident_gb = lambda _name="": 6.10  # type: ignore[assignment]

    # ---- the exact case that was reported: a cloud teacher -----------------
    gpu.set_teacher_kind(False)
    split = gpu.vram_split()
    print()
    print(f"cloud teacher  -> teacher_gb {split.teacher_gb}  idle {split.idle_lmstudio_gb}")
    check(
        "a cloud run does not report an LM Studio model as its teacher",
        split.teacher_gb == 0.0,
        f"teacher_gb={split.teacher_gb}",
    )
    check(
        "the leftover model is still accounted for, as idle",
        split.idle_lmstudio_gb == 6.10,
        f"idle={split.idle_lmstudio_gb}",
    )
    check(
        "the panel is told the teacher is not local",
        split.teacher_is_local is False,
        str(split.teacher_is_local),
    )
    check(
        "the numbers still add up to what the card reports",
        abs((split.student_gb + split.teacher_gb + split.other_gb) - split.device_used_gb) < 0.05,
        f"{split.student_gb} + {split.teacher_gb} + {split.other_gb} vs {split.device_used_gb}",
    )

    # ---- a local teacher still shows up as the teacher ---------------------
    gpu.set_teacher_kind(True)
    split = gpu.vram_split()
    print()
    print(f"local teacher  -> teacher_gb {split.teacher_gb}  idle {split.idle_lmstudio_gb}")
    check(
        "a local run still reports the model as its teacher",
        split.teacher_gb > 6.0,
        f"teacher_gb={split.teacher_gb}",
    )
    check(
        "nothing is called idle when the teacher really is local",
        split.idle_lmstudio_gb == 0.0,
        f"idle={split.idle_lmstudio_gb}",
    )

    # ---- before the run says anything, keep the old behaviour -------------
    gpu.set_teacher_kind(None)
    gpu.LAST_TEACHER_GB = 0.0
    split = gpu.vram_split()
    print()
    print(f"unknown        -> teacher_gb {split.teacher_gb}  is_local {split.teacher_is_local}")
    check(
        "an unknown teacher does not crash and does not invent idle memory",
        split.idle_lmstudio_gb == 0.0,
        f"idle={split.idle_lmstudio_gb}",
    )

    # ---- the UI must actually use the flag --------------------------------
    app_js = (Path(__file__).resolve().parent.parent / "web" / "app.js").read_text(encoding="utf-8")
    check(
        "the page checks whether the teacher is local",
        "teacher_is_local" in app_js,
        "looking for teacher_is_local in app.js",
    )
    check(
        "the page can say a model is idle in LM Studio",
        "idle in LM Studio" in app_js,
        "looking for the idle label",
    )
    # The old code claimed unconditionally that a loaded LM Studio model was
    # this run's teacher. That phrasing may still appear for a local run, so
    # require the cloud branch to be handled before any teacher claim is made.
    cloud_branch = app_js.find("split.teacher_is_local === false")
    teacher_claim = app_js.find("The teacher is the one on the card right now")
    check(
        "the cloud case is handled before any 'the teacher is on the card' claim",
        cloud_branch != -1 and (teacher_claim == -1 or cloud_branch < teacher_claim),
        f"cloud@{cloud_branch} claim@{teacher_claim}",
    )
    check(
        "the page explains that a cloud teacher never uses the card",
        "cloud API, so it never uses your card" in app_js,
        "looking for the cloud explanation",
    )

    print()
    if failures:
        print(f"{failures} check(s) failed.")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
