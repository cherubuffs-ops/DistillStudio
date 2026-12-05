"""
Check the installed-model catalog without needing LM Studio or Ollama running.

Run:  .venv\\Scripts\\python.exe tools\\catalog_test.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distillstudio import catalog, model  # noqa: E402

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
    print("=== Reading model sizes ===")
    check("3.1B parses", catalog._params_from_string("3.1B") == 3.1)
    check("720M parses", catalog._params_from_string("720M") == 0.72)
    check("blank parses to 0", catalog._params_from_string("") == 0.0)

    print("\n=== Mapping an installed name to trainable weights ===")
    repo, note = catalog.map_to_repo("qwen2-5-3b-q4km", "qwen2", 3.1)
    check("qwen 3B maps", repo == "Qwen/Qwen2.5-3B-Instruct", repo)
    repo, _ = catalog.map_to_repo("TinyLlama-1.1B-Chat-v1.0-GGUF", "llama", 1.1)
    check("tinyllama maps", repo == "TinyLlama/TinyLlama-1.1B-Chat-v1.0", repo)
    repo, note = catalog.map_to_repo("some-random-24b", "llama", 24.0)
    check("24B is refused", repo == "" and "larger" in note.lower(), note[:40])
    repo, note = catalog.map_to_repo("mystery-model", "unknownarch", 2.0)
    check("unknown arch is refused, not guessed", repo == "", note[:40])

    print("\n=== Sizes above the card are never trainable ===")
    small = catalog.InstalledModel("tiny", "lmstudio", 1.1, "llama", 1.0, "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    big = catalog.InstalledModel("huge", "lmstudio", 24.0, "llama", 14.0, "")
    check("small model is trainable", small.trainable is True)
    check("24B is not trainable", big.trainable is False)
    inv = catalog.Inventory(models=[small, big])
    check("inventory filters", [m.name for m in inv.trainable()] == ["tiny"])
    check("inventory reports the too-big ones", [m.name for m in inv.too_big()] == ["huge"])

    print("\n=== Turning a repo into a training plan ===")
    spec = model.spec_from_repo("TinyLlama/TinyLlama-1.1B-Chat-v1.0", 1.1)
    check("repo is kept", spec.repo == "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    check("1.1B trains without QLoRA", spec.use_qlora is False)
    spec3 = model.spec_from_repo("Qwen/Qwen2.5-3B-Instruct", 3.0)
    check("3B uses QLoRA", spec3.use_qlora is True)
    check("built-in repo keeps its nice name", spec3.label == "Qwen2.5-3B-Instruct", spec3.label)
    spec_u = model.spec_from_repo("Qwen/Qwen2.5-7B-Instruct")
    check("unknown size assumes QLoRA", spec_u.use_qlora is True)
    try:
        model.spec_from_repo("no-slash-here")
        check("bad repo id is rejected", False)
    except ValueError:
        check("bad repo id is rejected", True)

    print("\n=== Every installed model is either offered or explained ===")
    inv = catalog.scan_all()
    offered = inv.trainable()
    explained = inv.models
    check(
        "every model is either trainable or has a reason",
        all(m.trainable or m.note for m in explained),
        f"{len(offered)} offered, {len(explained)} total",
    )
    check(
        "no offered model is oversized",
        all(m.params_b <= catalog.MAX_TRAINABLE_B for m in offered),
    )
    # A too-big model must say so, even when its name matches a known family.
    _repo, big_note = catalog.map_to_repo("qwen3.5-9b", "qwen35", 9.0)
    check(
        "an oversized model says it is too big, not 'matched by name'",
        "larger than" in big_note.lower(),
        big_note[:50],
    )
    # A 4B model is the largest that fits and must be selectable.
    repo_4b, _note = catalog.map_to_repo("qwen3-4b-instruct-2507", "qwen3", 4.0)
    check("a 4B model is selectable", bool(repo_4b), repo_4b)

    print()
    if failures:
        print(f"{failures} check(s) failed.")
    else:
        print("All checks passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
