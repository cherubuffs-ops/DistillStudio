"""
Library: import books, extract clean text, split into training chunks.

Supported inputs:
  * .txt  - plain text, encoding sniffed
  * .epub - zipped XHTML, chapters concatenated
  * .pdf  - text layer extracted with pypdf
  * .gutenberg - books downloaded from Project Gutenberg by id

Each book is stored as one JSON file in data/library/ so the app can restart
without re-parsing. Chunks are the training unit: roughly 1200 characters of
prose with a small overlap so a sentence split across a boundary still appears.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import LIBRARY_DIR

# --- Gutenberg --------------------------------------------------------------
# www.gutenberg.org is unreachable from some networks (it 503s). pglaf.org is
# the official Project Gutenberg mirror and served every id we tested.
GUTENDEX_BASE = "https://gutendex.com/books"
MIRROR_BASES = [
    "https://gutenberg.pglaf.org/cache/epub/{id}/pg{id}.txt",
    "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt",
    "https://www.gutenberg.org/files/{id}/{id}-0.txt",
]

# Verified to exist and download. Used to populate the built-in picker.
GUTENBERG_PICKS = [
    {"id": 11, "title": "Alice's Adventures in Wonderland", "author": "Lewis Carroll"},
    {"id": 1342, "title": "Pride and Prejudice", "author": "Jane Austen"},
    {"id": 84, "title": "Frankenstein", "author": "Mary Shelley"},
    {"id": 2701, "title": "Moby Dick", "author": "Herman Melville"},
    {"id": 1661, "title": "The Adventures of Sherlock Holmes", "author": "Arthur Conan Doyle"},
    {"id": 98, "title": "A Tale of Two Cities", "author": "Charles Dickens"},
    {"id": 345, "title": "Dracula", "author": "Bram Stoker"},
    {"id": 5200, "title": "The Metamorphosis", "author": "Franz Kafka"},
    {"id": 132, "title": "The Art of War", "author": "Sun Tzu"},
    {"id": 2680, "title": "Meditations", "author": "Marcus Aurelius"},
]

UA = "DistillStudio/0.1 (local fine-tuning app)"

CHUNK_CHARS = 1200
CHUNK_OVERLAP = 150
MIN_BOOK_CHARS = 500

_lock = threading.Lock()


# --- Data model ------------------------------------------------------------
@dataclass
class Book:
    book_id: str
    title: str
    source: str           # "file" | "gutenberg"
    filename: str
    chars: int
    chunks: int
    text_file: str        # relative to LIBRARY_DIR
    added: str = ""


def _meta_path() -> Path:
    return LIBRARY_DIR / "index.json"


def _load_index() -> dict[str, dict]:
    p = _meta_path()
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_index(index: dict[str, dict]) -> None:
    _meta_path().write_text(json.dumps(index, indent=2), encoding="utf-8")


def list_books() -> list[Book]:
    with _lock:
        index = _load_index()
    books = [Book(**v) for v in index.values()]
    books.sort(key=lambda b: (b.title or "").lower())
    return books


# --- Text extraction -------------------------------------------------------
_WS = re.compile(r"[ \t\u00a0]+")
_MULTI_NL = re.compile(r"\n{3,}")


def clean_text(raw: str) -> str:
    """Normalise whitespace without destroying paragraph structure."""
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    raw = raw.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    raw = raw.replace("\ufeff", "")
    raw = _WS.sub(" ", raw)
    raw = _MULTI_NL.sub("\n\n", raw)
    # Drop lines that are only page numbers / roman numerals.
    lines = []
    for ln in raw.split("\n"):
        s = ln.strip()
        if not s:
            lines.append("")
            continue
        if len(s) < 6 and re.fullmatch(r"[ivxlcdmIVXLCDM0-9.\-]+", s):
            continue
        lines.append(s)
    return "\n".join(lines).strip()


def strip_gutenberg_header_footer(text: str) -> str:
    """Remove the licence boilerplate Gutenberg wraps around every ebook."""
    start = re.search(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", text, re.I)
    if start:
        text = text[start.end():]
    end = re.search(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", text, re.I)
    if end:
        text = text[: end.start()]
    return text.strip()


def _decode_bytes(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace")


def extract_txt(path: Path) -> str:
    return clean_text(_decode_bytes(path.read_bytes()))


_HTML_TAG = re.compile(r"<[^>]+>")
_SCRIPT = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.I | re.S)
_BLOCK_END = re.compile(r"</(p|div|h[1-6]|br|li|tr)\s*>", re.I)


def extract_epub(path: Path) -> str:
    """Read every XHTML document in reading order and flatten to text."""
    parts: list[str] = []
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith((".xhtml", ".html", ".htm"))]
        names.sort()
        for name in names:
            try:
                html = _decode_bytes(zf.read(name))
            except Exception:
                continue
            html = _SCRIPT.sub(" ", html)
            html = _BLOCK_END.sub("\n\n", html)
            html = _HTML_TAG.sub(" ", html)
            text = _unescape(html)
            if len(text.strip()) > 200:
                parts.append(text)
    return clean_text("\n\n".join(parts))


def _unescape(s: str) -> str:
    import html as _html

    return _html.unescape(s)


def extract_pdf(path: Path) -> str:
    """Read the text layer. Raises ValueError with a clear reason if there is none."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    images = 0
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
        try:
            images += len(page.images)
        except Exception:
            pass

    text = clean_text("\n\n".join(pages))
    if len(text) < MIN_BOOK_CHARS:
        # A PDF with many pages and almost no text is a scan: the letters are
        # pixels, not characters. (Image-object counting is unreliable, so use
        # text density per page instead.)
        page_count = len(reader.pages)
        density = len(text) / max(page_count, 1)
        if density < 200:
            raise ValueError(
                f"'{path.name}' is a scanned PDF — {page_count} page(s) but only "
                f"{len(text)} characters of real text, so there is almost nothing to read. "
                f"DistillStudio needs PDFs with selectable text. (Open it and try "
                f"highlighting a sentence: if you can't, it's a scan.)"
            )
        raise ValueError(
            f"'{path.name}' only contains {len(text)} characters of text, which is too "
            f"little to learn from (need at least {MIN_BOOK_CHARS})."
        )
    return text


EXTRACTORS = {
    ".txt": extract_txt,
    ".text": extract_txt,
    ".epub": extract_epub,
    ".pdf": extract_pdf,
}


# --- Chunking --------------------------------------------------------------
_SENT_END = re.compile(r"(?<=[.!?])\s+")


def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split on paragraph then sentence boundaries, honouring a size target."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    pieces: list[str] = []
    for para in paragraphs:
        if len(para) <= size:
            pieces.append(para)
            continue
        # Long paragraph: accumulate sentences up to ~size characters.
        buf = ""
        for sent in _SENT_END.split(para):
            if len(buf) + len(sent) + 1 <= size:
                buf = f"{buf} {sent}".strip()
            else:
                if buf:
                    pieces.append(buf)
                buf = sent if len(sent) <= size else sent[:size]
        if buf:
            pieces.append(buf)

    chunks: list[str] = []
    buf = ""
    for piece in pieces:
        if len(buf) + len(piece) + 2 <= size:
            buf = f"{buf}\n\n{piece}".strip()
        else:
            if buf:
                chunks.append(buf)
            tail = buf[-overlap:] if overlap and buf else ""
            buf = f"{tail}\n\n{piece}".strip() if tail else piece
    if buf:
        chunks.append(buf)
    return [c for c in chunks if len(c.strip()) > 80]


# --- Public API ------------------------------------------------------------
def add_text(title: str, text: str, source: str, filename: str) -> Book:
    """Store cleaned text and index it. Raises ValueError if unusable."""
    text = clean_text(text)
    if len(text) < MIN_BOOK_CHARS:
        raise ValueError(
            f"Only {len(text)} characters of text were found in '{filename}'. "
            "If this is a PDF it may be a scan with no text layer."
        )
    chunks = chunk_text(text)

    book_id = hashlib.sha1(f"{title}:{filename}".encode("utf-8")).hexdigest()[:16]
    text_rel = f"{book_id}.txt"
    (LIBRARY_DIR / text_rel).write_text(text, encoding="utf-8")

    import datetime as _dt

    book = Book(
        book_id=book_id,
        title=title or filename,
        source=source,
        filename=filename,
        chars=len(text),
        chunks=len(chunks),
        text_file=text_rel,
        added=_dt.datetime.now().isoformat(timespec="seconds"),
    )
    with _lock:
        index = _load_index()
        index[book_id] = asdict(book)
        _save_index(index)
    return book


def add_file(path: str | Path) -> Book:
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in EXTRACTORS:
        raise ValueError(f"'{p.suffix}' is not supported. Use .pdf, .txt or .epub.")
    if not p.exists():
        raise ValueError(f"File not found: {p}")
    text = EXTRACTORS[ext](p)
    return add_text(p.stem, text, "file", p.name)


def remove_book(book_id: str) -> None:
    with _lock:
        index = _load_index()
        entry = index.pop(book_id, None)
        if entry:
            try:
                (LIBRARY_DIR / entry["text_file"]).unlink(missing_ok=True)
            except Exception:
                pass
            _save_index(index)


def book_text(book: Book) -> str:
    return (LIBRARY_DIR / book.text_file).read_text(encoding="utf-8")


def library_chunks() -> list[dict]:
    """All chunks across the library, tagged with their source book."""
    out: list[dict] = []
    for b in list_books():
        for i, c in enumerate(chunk_text(book_text(b))):
            out.append({"text": c, "book": b.title, "chunk": i})
    return out


def library_stats() -> tuple[int, int, int]:
    books = list_books()
    return len(books), sum(b.chunks for b in books), sum(b.chars for b in books)


# --- Gutenberg download ----------------------------------------------------
def _http_get(url: str, timeout: int = 45) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            raise urllib.error.HTTPError(url, resp.status, "bad status", resp.headers, None)
        return resp.read()


def download_gutenberg(book_id: int, title: str | None = None, author: str = "") -> Book:
    """Download raw text, preferring the mirror that responds fastest."""
    errors = []
    for tmpl in MIRROR_BASES:
        url = tmpl.format(id=book_id)
        try:
            raw = _http_get(url)
        except Exception as exc:
            errors.append(f"{url} -> {exc}")
            continue
        text = strip_gutenberg_header_footer(_decode_bytes(raw))
        if len(text) < MIN_BOOK_CHARS:
            errors.append(f"{url} -> too little text")
            continue
        return add_text(title or f"Gutenberg #{book_id}", text, "gutenberg", f"pg{book_id}.txt")
    raise RuntimeError(
        "Could not download this book from Project Gutenberg. "
        f"Tried {len(MIRROR_BASES)} mirrors. Last error: {errors[-1] if errors else 'unknown'}"
    )


def search_gutenberg(query: str, limit: int = 8) -> list[dict]:
    """Title search via Gutendex. Falls back to the built-in list on failure."""
    q = (query or "").strip()
    if not q:
        return GUTENBERG_PICKS[:limit]
    url = f"{GUTENDEX_BASE}?search={urllib.parse.quote(q)}&languages=en"
    try:
        payload = json.loads(_http_get(url, timeout=20))
        results = []
        for item in payload.get("results", [])[:limit]:
            results.append(
                {
                    "id": item["id"],
                    "title": item.get("title", f"#{item['id']}"),
                    "author": ", ".join(a.get("name", "") for a in item.get("authors", [])),
                }
            )
        return results or GUTENBERG_PICKS[:limit]
    except Exception:
        # Network search is a convenience; never block the UI on it.
        lowered = q.lower()
        return [b for b in GUTENBERG_PICKS if lowered in b["title"].lower()] or GUTENBERG_PICKS[:limit]
