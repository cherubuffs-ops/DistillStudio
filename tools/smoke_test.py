r"""
Smoke test for the parts of DistillStudio that do not need a GPU.

Run:  .venv\Scripts\python.exe tools\smoke_test.py

Checks, in order:
  1. library download from Project Gutenberg
  2. chunking quality
  3. plain-text and EPUB import
  4. settings round-trip (API key persistence)
  5. Gradio imports
"""

from __future__ import annotations

import sys
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distillstudio import library as L  # noqa: E402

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
    print("=== 1. Gutenberg download ===")
    try:
        book = L.download_gutenberg(11, "Alice's Adventures in Wonderland", "Lewis Carroll")
        check("download", True, f"{book.chars:,} chars, {book.chunks} chunks")
        text = L.book_text(book)
        check("header stripped", "PROJECT GUTENBERG" not in text[:3000])
        check("content present", "Alice" in text[:5000])
    except Exception as exc:
        check("download", False, str(exc))
        return 1

    print("\n=== 2. Chunking ===")
    chunks = L.library_chunks()
    check("chunks produced", len(chunks) > 10, f"{len(chunks)} chunks")
    sizes = [len(c["text"]) for c in chunks]
    oversize = [s for s in sizes if s > L.CHUNK_CHARS * 1.35]
    check("no runaway chunks", not oversize, f"max {max(sizes)} chars")
    check(
        "chunks tagged with book",
        all(c["book"] for c in chunks),
        chunks[0]["book"],
    )

    print("\n=== 3. Text and EPUB import ===")
    with tempfile.TemporaryDirectory() as td:
        txt = Path(td) / "sample.txt"
        txt.write_text(
            "Chapter One.\n\n" + ("The quick brown fox jumped over the gate. " * 60) + "\n\nThe end.",
            encoding="utf-8",
        )
        b1 = L.add_file(txt)
        check("txt import", b1.chunks >= 1, f"{b1.chars} chars, {b1.chunks} chunks")

        epub = Path(td) / "sample.epub"
        import zipfile

        with zipfile.ZipFile(epub, "w") as zf:
            zf.writestr(
                "ch1.xhtml",
                "<html><body><h1>One</h1>"
                + "".join(f"<p>Paragraph {i} of the sample epub book, with words.</p>" for i in range(80))
                + "</body></html>",
            )
        b2 = L.add_file(epub)
        check("epub import", b2.chars > 1000, f"{b2.chars} chars, {b2.chunks} chunks")
        check("html tags stripped", "<p>" not in L.book_text(b2))

        bad = Path(td) / "empty.txt"
        bad.write_text("too short", encoding="utf-8")
        try:
            L.add_file(bad)
            check("short file rejected", False)
        except ValueError:
            check("short file rejected", True)

        for b in (b1, b2):
            L.remove_book(b.book_id)

    print("\n=== 4. Settings (API key storage) ===")
    from distillstudio import config

    original = config.load_settings()
    config.save_settings({"coach_api_key": "example-coach-key"})
    reread = config.load_settings()
    check("key persists", reread["coach_api_key"] == "example-coach-key")
    check("stored outside project", config.SETTINGS_PATH.parent.name == "DistillStudio")
    check(
        "not in project folder",
        "DistillStudio" not in str(config.SETTINGS_PATH.parent.parent.parent),
    )
    config.save_settings({"coach_api_key": original.get("coach_api_key", "")})

    print("\n=== 5. GUI dependencies ===")
    import gradio as gr

    check("gradio", gr.__version__)
    check("gr.Timer", hasattr(gr, "Timer"))
    check("gr.LinePlot", hasattr(gr, "LinePlot"))

    print()
    if failures:
        print(f"{failures} check(s) failed.")
    else:
        print("All checks passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
