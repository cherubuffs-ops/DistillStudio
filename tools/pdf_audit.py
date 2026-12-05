r"""
Why do some PDFs fail? Try every PDF the user has and report per-file outcome.

Run:  .venv\Scripts\python.exe tools\pdf_audit.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distillstudio import library as L  # noqa: E402

SEARCH = [
    Path.home() / "Downloads",
    Path.home() / "Downloads" / "TRAINMODEL" / "Documents",
    Path.home() / "Documents",
]


def main() -> int:
    seen: dict[str, Path] = {}
    for base in SEARCH:
        if not base.exists():
            continue
        for p in base.glob("*.pdf"):
            seen.setdefault(p.name, p)

    if not seen:
        print("No PDFs found in the usual folders.")
        return 0

    already = {b.filename for b in L.list_books()}
    ok = fail = skip = 0

    for name, path in sorted(seen.items()):
        if name in already:
            print(f"  [in library] {name}")
            skip += 1
            continue
        try:
            text = L.extract_pdf(path)
            chars = len(L.clean_text(text))
            if chars < L.MIN_BOOK_CHARS:
                print(f"  [NO TEXT]    {name}  ({chars} chars) - likely a scan")
                fail += 1
            else:
                print(f"  [OK]         {name}  ({chars:,} chars)")
                ok += 1
        except Exception as exc:  # noqa: BLE001
            print(f"  [ERROR]      {name}  -> {type(exc).__name__}: {str(exc)[:100]}")
            fail += 1

    print(f"\nok={ok} failed={fail} already_in_library={skip}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
