"""
Run every offline check in one go.

Run:  .venv\\Scripts\\python.exe tools\\run_all_tests.py
Exits non-zero if any suite fails, so it can gate a commit.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUITES = [
    ("catalog mapping", "tools/catalog_test.py"),
    ("topic generation", "tools/topic_logic_test.py"),
    ("eval and keep rule", "tools/eval_logic_test.py"),
    ("spend cap", "tools/budget_test.py"),
    ("my models", "tools/my_models_test.py"),
    ("teacher context", "tools/context_check.py"),
    ("video memory attribution", "tools/vram_attribution_check.py"),
    ("live progress", "tools/progress_check.py"),
    ("exact answer marking", "tools/exact_match_check.py"),
    ("run isolation and stop", "tools/run_isolation_check.py"),
    ("run bar and pause", "tools/run_bar_check.py"),
]


def main() -> int:
    failures = 0
    for label, script in SUITES:
        print(f"--- {label} ---")
        proc = subprocess.run(
            [sys.executable, str(ROOT / script)],
            cwd=str(ROOT),
            capture_output=True,
        )
        out = (proc.stdout or b"").decode("utf-8", "replace")
        err = (proc.stderr or b"").decode("utf-8", "replace")
        lines = [line for line in out.strip().splitlines() if line.strip()]
        print("   ", lines[-1] if lines else "(no output)")
        if proc.returncode != 0:
            failures += 1
            print(out[-1500:])
            print(err[-600:])
    print()
    if failures:
        print(f"{failures} suite(s) failed.")
        return 1
    print(f"All {len(SUITES)} suites passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
