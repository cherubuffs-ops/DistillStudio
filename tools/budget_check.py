"""
One small live teacher call: estimate versus the dollars actually recorded.

Run:  .venv\\Scripts\\python.exe tools\\budget_check.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distillstudio import data_gen  # noqa: E402
from distillstudio.budget import SpendLedger  # noqa: E402


def main() -> int:
    teacher = data_gen.Teacher("http://127.0.0.1:1234/v1", "", "local")
    names = teacher.list_models()
    if not names:
        print("FAIL: no local teacher")
        return 1
    teacher = data_gen.Teacher("http://127.0.0.1:1234/v1", names[0], "local")
    ledger = SpendLedger(2.0, teacher.model)
    estimate = ledger.preflight(2)
    print(f"teacher: {teacher.model}")
    print(f"preflight for 2 calls at this model's price: ${estimate:.4f}")
    with tempfile.TemporaryDirectory() as td:
        result = data_gen.generate_topic_pairs(
            teacher,
            "photosynthesis",
            target_pairs=4,
            reference_chunks=[],
            out_root=Path(td),
            pairs_per_call=4,
            subtopic_count=1,
            budget=ledger,
            on_progress=print,
        )
    print(result.message)
    print(
        f"actual ${ledger.spent:.4f} from {ledger.prompt_tokens} prompt tokens "
        f"and {ledger.completion_tokens} completion tokens"
    )
    print(f"estimate ${estimate:.4f} vs actual ${ledger.spent:.4f}")
    ok = ledger.prompt_tokens > 0 and ledger.completion_tokens > 0 and ledger.spent <= 2.0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
