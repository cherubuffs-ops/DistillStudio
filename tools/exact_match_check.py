"""
Check that an exact-marked answer is only credited when it is actually right.

The bug this guards: a wrong answer scored 10.0 and the screen called it "no
verdict". Two separate defects in evaluate.exact_points:

  1. The number regex had no word boundaries, so a key of "DDR5" matched the
     digit "5" inside the word, and the answer was graded as a number.
  2. numeric_match compared only the LAST number in the key, so any reply that
     contained that digit anywhere scored full marks.

Measured on a real run (AMD AM5 CPUs): the student answered "16GB DDR4" to
"DDR5" and "not PCIe 5.0" to a PCIe 5.0 key. Both scored 10.0. Recomputing the
whole run with the fix moved the topic score from 25.12 to 14.40.

Run:  .venv\\Scripts\\python.exe tools\\exact_match_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distillstudio import evaluate  # noqa: E402

PASS, FAIL = "[ok]", "[FAIL]"
failures = 0


def check(label: str, condition: bool, detail: str = "") -> None:
    global failures
    if condition:
        print(f"{PASS} {label}" + (f"  ({detail})" if detail else ""))
    else:
        failures += 1
        print(f"{FAIL} {label}" + (f"  ({detail})" if detail else ""))


def pts(reply: str, expected: str) -> float:
    return evaluate.exact_points(reply, expected)


def main() -> int:
    print("=" * 62)
    print(" DistillStudio - exact answer marking")
    print("=" * 62)

    # ---- the two answers from the run that scored 10.0 while wrong --------
    ddr4 = (
        "16GB DDR4 3200MHz. The AM5 socket is backwards compatible with older "
        "DDR4 memory modules up to 3200 MHz."
    )
    check('"16GB DDR4" is not a correct answer to "DDR5"', pts(ddr4, "DDR5") == 0.0, str(pts(ddr4, "DDR5")))

    pcie = (
        "AM5 is backwards compatible with PCIe 4.0 (and earlier) but not PCIe 5.0. "
        "The first generation of AM5 boards will support PCIe 4.0 only."
    )
    key = "AM5 Ryzen 7000 series processors added support for PCI Express 5.0."
    check("a reply that denies PCIe 5.0 does not score", pts(pcie, key) == 0.0, str(pts(pcie, key)))

    # ---- digits inside a product name are not quantities ------------------
    check("DDR5 in the reply is right for DDR5", pts("AM5 requires DDR5 memory.", "DDR5") == 10.0)
    check("the bare word DDR5 is right", pts("DDR5", "DDR5") == 10.0)
    check("DDR4 never satisfies DDR5", pts("DDR4 only", "DDR5") == 0.0)
    check("AM5 does not satisfy 5.0", pts("AM5 only", "5.0") == 0.0)
    check("a 5070 Ti is not a 5", pts("RTX 5070 Ti", "5") == 0.0)

    # ---- every number in the key must appear, not just the last ----------
    check(
        "a key with two numbers needs both",
        pts("supports PCI Express 5.0", "Ryzen 7000 series with PCI Express 5.0") == 0.0,
        "7000 missing should not pass",
    )
    check(
        "a key with two numbers passes when both are present",
        pts("Ryzen 7000 series supports PCI Express 5.0",
            "Ryzen 7000 series with PCI Express 5.0") == 10.0,
    )

    # ---- plain numbers, yes/no and years must keep working ---------------
    check("a bare number key still works", pts("The answer is 45.", "45") == 10.0)
    check("a wrong bare number still misses", pts("about fifty", "45") == 0.0)
    check("a year inside a longer date does not match", pts("in 2012", "12") == 0.0)
    check("yes still works", pts("Yes.", "yes") == 10.0)
    check("do not know is not yes", pts("I do not know", "yes") == 0.0)
    check("a word key still works", pts("pineapple", "pineapple") == 10.0)

    # ---- a sentence-shaped key is not a short answer ---------------------
    # The prompt asks for a short answer of at most 6 words. Grok returned a
    # whole sentence as the key for a short question; graded exactly, only a
    # verbatim copy could ever score. Such an item must become an open one.
    source = (Path(__file__).resolve().parent.parent / "distillstudio" / "evaluate.py").read_text(
        encoding="utf-8"
    )
    check(
        "an over-long 'short' answer is demoted to an open question",
        'len(answer.split()) > 6 and kind == "short"' in source.replace("'", '"'),
        "the guard in _add",
    )
    check("a sentence key is not graded as a verbatim copy",
         pts("Ryzen 7000 series supports PCI Express 5.0", key) == 10.0,
         "naming both numbers is enough")
    check("a sentence key still rejects the wrong answer",
         pts(pcie, key) == 0.0, "the real reply denies PCIe 5.0")
    check("a sentence key needs every number present",
         pts("supports PCI Express 5.0", key) == 0.0, "7000 is missing")

    # ---- the screen must not say "no verdict" over a real exact check ----
    app_js = (Path(__file__).resolve().parent.parent / "web" / "app.js").read_text(encoding="utf-8")
    check(
        "the page labels an exact check as an exact check",
        'c.basis === "exact"' in app_js,
        "app.js",
    )
    check('the page no longer prints a bare "no verdict"', '"no verdict"' not in app_js, "app.js")
    check(
        "exact items record how they were graded",
        '"basis": "exact"' in source,
        "score_answers",
    )

    print()
    if failures:
        print(f"{failures} check(s) failed.")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
