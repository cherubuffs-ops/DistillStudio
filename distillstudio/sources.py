"""
Find real evidence for quiz answer keys, once, when the quiz is written.

The problem this solves: the same small model writes the quiz and judges the
answers, so a wrong key or a vague question quietly corrupts the score. Here the
key is grounded in text that came from somewhere other than that model:

  * Wikipedia, through its free API (no key needed).
  * Any extra MediaWiki site the user adds (a game wiki, a company wiki).
  * A folder of the user's own notes (.txt, .md, .pdf).

A quiz is written once and reused, so lookups happen once too. That keeps scores
comparable between runs, and means a slow network only ever costs the first run.

Nothing here is a promise of truth. Every question ends up with exactly one
label: "source-backed" (with a link), "computed" (math, solved with sympy), or
"unverified" (teacher only). The label comes from the snippet, never from the
model saying so.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from .config import DATA_DIR

CACHE_DIR = DATA_DIR / "sources_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

LOOKUP_TIMEOUT = 10.0          # seconds per request
MIN_SECONDS_BETWEEN = 2.0      # Wikipedia rate limits hard; one every two seconds is safe
USER_AGENT = "DistillStudio/0.1 (local topic distillation; contact: local user)"

_lock = threading.Lock()
_last_call = 0.0


@dataclass
class Snippet:
    text: str
    url: str = ""
    title: str = ""
    source: str = ""

    def as_dict(self) -> dict:
        return {"text": self.text[:1200], "url": self.url, "title": self.title, "source": self.source}


@dataclass
class Evidence:
    label: str = "unverified"      # "source-backed" | "computed" | "unverified"
    snippets: list[Snippet] = field(default_factory=list)
    note: str = ""

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "note": self.note,
            "snippets": [s.as_dict() for s in self.snippets],
        }

    @property
    def url(self) -> str:
        return self.snippets[0].url if self.snippets else ""


def _throttle() -> None:
    """Keep requests to sources gentle. Shared by every lookup in this process."""
    global _last_call
    with _lock:
        wait = MIN_SECONDS_BETWEEN - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.time()


def _cache_key(kind: str, value: str) -> Path:
    digest = hashlib.sha1(f"{kind}::{value}".encode("utf-8")).hexdigest()[:20]
    return CACHE_DIR / f"{digest}.json"


def _cache_read(kind: str, value: str) -> dict | None:
    path = _cache_key(kind, value)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _cache_write(kind: str, value: str, payload: dict) -> None:
    try:
        _cache_key(kind, value).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception:
        pass


def _get_json(url: str, retries: int = 3) -> dict | None:
    """
    Fetch JSON, backing off when the server asks us to.

    Wikipedia answers a burst with HTTP 429, which used to look like "no
    results" and got cached as a permanent failure. A 429 is retried with a
    growing wait instead.
    """
    for attempt in range(retries):
        _throttle()
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=LOOKUP_TIMEOUT) as response:
                return json.loads(response.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                time.sleep(2.0 * (attempt + 1))
                continue
            return None
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
            if attempt < retries - 1:
                time.sleep(1.0)
                continue
            return None
    return None


def _clean(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _search_terms(question: str, max_terms: int = 8) -> str:
    """
    Turn a long question into a short search query.

    Wikipedia's search does badly with full sentences: "Describe the political
    and religious significance of the city that served as the capital of the
    Byzantine Empire" returns Trebizond, not Constantinople. A handful of
    content words works far better.
    """
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]+", question or "")
    stop = {
        "what", "which", "when", "where", "who", "why", "how", "describe", "explain",
        "identify", "detail", "discuss", "list", "name", "give", "state", "compare",
        "the", "and", "for", "with", "that", "this", "from", "was", "were", "are",
        "did", "does", "had", "has", "have", "into", "about", "their", "there",
        "they", "them", "its", "his", "her", "your", "you", "not", "but", "also",
        "significant", "significance", "primary", "main", "major", "important",
        "specific", "process", "function", "role", "term", "describe", "explain",
    }
    kept = [w for w in words if w.lower() not in stop and len(w) > 2]
    # Keep capitalised words first: they are usually the names that matter.
    proper = [w for w in kept if w[:1].isupper()]
    rest = [w for w in kept if not w[:1].isupper()]
    chosen = (proper + rest)[:max_terms]
    return " ".join(chosen) or question[:80]


def wikipedia_lookup(question: str, limit: int = 2) -> list[Snippet]:
    """
    Search Wikipedia and return the plain-text intro of the best pages.

    Two searches, because one short query often misses: the first uses the
    question's own key terms, the second adds the topic. The page whose text
    overlaps the question most wins. Cached on success, so a repeated topic is
    instant and a rate-limited moment is never remembered as "no results".
    """
    cached = _cache_read("wikipedia", question)
    if cached is not None and cached.get("snippets"):
        return [Snippet(**row) for row in cached.get("snippets", [])]

    terms = _search_terms(question)
    queries = [terms]
    extra = _search_terms(question, max_terms=3)
    if extra and extra != terms:
        queries.append(extra)

    results: dict[str, Snippet] = {}
    for query_terms in queries:
        query = urllib.parse.quote(query_terms[:200])
        search = _get_json(
            "https://en.wikipedia.org/w/api.php?action=query&list=search&format=json"
            f"&srsearch={query}&srlimit={limit}&srnamespace=0"
        )
        if not search:
            continue
        titles = [row.get("title") for row in (search.get("query", {}).get("search") or [])][:limit]
        for snippet in _fetch_extracts([t for t in titles if t], "Wikipedia", "https://en.wikipedia.org/wiki/"):
            results.setdefault(snippet.title, snippet)
        if len(results) >= 3:
            break

    if not results:
        # Do not cache a failed request. Caching it would make one rate-limited
        # moment a permanent "no results" for that question.
        return []

    question_words = _note_words(question)

    def score(snippet: Snippet) -> float:
        words = _note_words(snippet.text[:800] + " " + snippet.title)
        if not words:
            return 0.0
        return len(question_words & words) / max(1, len(question_words))

    ranked = sorted(results.values(), key=score, reverse=True)[:limit]
    if ranked:
        _cache_write("wikipedia", question, {"snippets": [s.as_dict() for s in ranked]})
    return ranked
    titles = [row.get("title") for row in (search.get("query", {}).get("search") or [])][:limit]
    # One request can fetch the intro text for every title at once.
    snippets = _fetch_extracts(titles, "Wikipedia", "https://en.wikipedia.org/wiki/")
    if snippets:
        _cache_write("wikipedia", question, {"snippets": [s.as_dict() for s in snippets]})
        return snippets
    # Search matched but extracts failed (often a rate limit); do not cache.
    return [
        Snippet(text=_clean(row.get("snippet", ""))[:600],
                url="https://en.wikipedia.org/wiki/" + urllib.parse.quote(str(row.get("title", "")).replace(" ", "_")),
                title=str(row.get("title", "")), source="Wikipedia")
        for row in (search.get("query", {}).get("search") or [])[:limit]
        if row.get("title")
    ]


def _fetch_extracts(titles: list[str], source: str, base: str) -> list[Snippet]:
    """Fetch intro text for several pages in one request."""
    clean_titles = [t for t in titles if t]
    if not clean_titles:
        return []
    joined = urllib.parse.quote("|".join(clean_titles))
    detail = _get_json(
        "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1"
        f"&exintro=1&format=json&titles={joined}"
    ) if source == "Wikipedia" else None
    if not detail:
        return []
    out: list[Snippet] = []
    for page_info in ((detail.get("query", {}).get("pages") or {}).values()):
        text = _clean(page_info.get("extract") or "")
        title = page_info.get("title") or ""
        if not text:
            continue
        out.append(
            Snippet(
                text=text[:1500],
                url=base + urllib.parse.quote(title.replace(" ", "_")),
                title=title,
                source=source,
            )
        )
    return out


def mediawiki_lookup(base_url: str, question: str, limit: int = 2) -> list[Snippet]:
    """Search any MediaWiki site the user added, using its own API."""
    base = (base_url or "").rstrip("/")
    if not base:
        return []
    cached = _cache_read("mediawiki", f"{base}|{question}")
    if cached is not None:
        return [Snippet(**row) for row in cached.get("snippets", [])]

    query = urllib.parse.quote(question[:200])
    search = _get_json(f"{base}/api.php?action=query&list=search&format=json&srsearch={query}&srlimit={limit}")
    snippets: list[Snippet] = []
    if search:
        for row in (search.get("query", {}).get("search") or [])[:limit]:
            title = row.get("title") or ""
            if not title:
                continue
            page = urllib.parse.quote(title.replace(" ", "_"))
            snippets.append(
                Snippet(
                    text=_clean(row.get("snippet", ""))[:600],
                    url=f"{base}/wiki/{page}",
                    title=title,
                    source=base,
                )
            )
    _cache_write("mediawiki", f"{base}|{question}", {"snippets": [s.as_dict() for s in snippets]})
    return snippets


def _note_chunks(folder: str) -> list[dict]:
    """Read every text note in a folder. Cached by folder path and file count."""
    if not folder:
        return []
    root = Path(folder)
    if not root.exists():
        return []
    files = sorted(
        [p for p in root.rglob("*") if p.suffix.lower() in {".txt", ".md"} and p.is_file()]
    )[:200]
    chunks: list[dict] = []
    for path in files:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        for i in range(0, len(text), 1200):
            chunks.append({"text": text[i : i + 1200], "name": path.name, "path": str(path)})
    return chunks


def _note_words(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]{3,}", (text or "").lower())
    return {w for w in words if w not in {"the", "and", "for", "with", "that", "this", "from"}}


def notes_lookup(folder: str, question: str, limit: int = 2) -> list[Snippet]:
    """Keyword search over the user's own notes. No embeddings needed."""
    chunks = _note_chunks(folder)
    if not chunks:
        return []
    wanted = _note_words(question)
    scored = []
    for chunk in chunks:
        words = _note_words(chunk["text"])
        if not words:
            continue
        overlap = len(wanted & words)
        if overlap:
            scored.append((overlap, chunk))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [
        Snippet(text=_clean(c["text"])[:900], url=f"file:///{c['path'].replace(chr(92), '/')}",
                title=c["name"], source="My files")
        for _score, c in scored[:limit]
    ]


# --- Math: computed, never searched ----------------------------------------
_MATH_HINT = re.compile(
    r"\b(solve|simplify|factor|expand|derivative|integral|equation|equals|"
    r"what is [-0-9x ()\^*/+.]+|how much is)\b",
    re.I,
)


def looks_like_math(question: str) -> bool:
    return bool(_MATH_HINT.search(question or "")) and bool(re.search(r"[0-9x^+*/=()-]", question or ""))


def solve_math(question: str) -> tuple[str, list[str]] | None:
    """
    Try to compute an answer. Returns (answer, [fact]) or None.

    Uses sympy, which is already installed with the training stack. Anything it
    cannot parse is simply not computed, and falls through to Unverified.
    """
    try:
        import sympy
        from sympy.parsing.sympy_parser import (
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )
    except Exception:
        return None

    text = (question or "").strip()
    # "What is 12 * 8?" -> "12 * 8"
    body = re.sub(r".*?\b(is|compute|calculate|evaluate|simplify|solve)\b", "", text, flags=re.I)
    body = body.strip(" ?.=:")
    body = body.replace("^", "**")
    if not body or not re.search(r"\d", body):
        return None
    transformations = standard_transformations + (implicit_multiplication_application,)
    try:
        if "=" in body and "x" in body.replace(" ", ""):
            left, right = body.split("=", 1)
            expr = sympy.Eq(
                parse_expr(left, transformations=transformations),
                parse_expr(right, transformations=transformations),
            )
            solutions = sympy.solve(expr)
            if not solutions:
                return None
            value = solutions[0]
            answer = str(value)
            return answer, [answer]
        expr = parse_expr(body, transformations=transformations)
        value = sympy.simplify(expr)
        if getattr(value, "is_rational", False):
            answer = str(value)
        elif value.is_number:
            # A whole number typed as 4.000000 must read as 4.
            approx = sympy.N(value, 10)
            try:
                number = float(approx)
                answer = str(int(number)) if number == int(number) else str(approx)
            except (TypeError, ValueError):
                answer = str(approx)
        else:
            answer = str(value)
        answer = answer.replace("**", "^")
        return answer, [answer]
    except Exception:
        return None


# --- Putting it together ---------------------------------------------------
def gather(question: str, settings: dict, cache_dir: Path | None = None) -> Evidence:
    """
    Collect evidence for one question from the enabled sources.

    Never raises and never blocks a run: a failed lookup becomes Unverified.
    """
    sources = (settings or {}).get("fact_sources") or {}
    mode = str(sources.get("mode") or "wikipedia")

    if mode == "off":
        return Evidence(label="unverified", note="Fact sources are off.")

    if looks_like_math(question):
        computed = solve_math(question)
        if computed:
            answer, facts = computed
            return Evidence(
                label="computed",
                note=f"Solved with sympy: {answer}",
                snippets=[Snippet(text=f"Computed: {answer}", title="Computed", source="sympy")],
            )

    snippets: list[Snippet] = []
    try:
        if mode in {"wikipedia", "mixed"} and sources.get("wikipedia", True):
            snippets.extend(wikipedia_lookup(question))
        for base in sources.get("sites") or []:
            if len(snippets) >= 3:
                break
            snippets.extend(mediawiki_lookup(str(base), question, limit=1))
        folder = str(sources.get("notes_folder") or "")
        if folder and mode in {"notes", "mixed", "wikipedia"}:
            snippets.extend(notes_lookup(folder, question, limit=2))
    except Exception:
        snippets = snippets  # a broken source must not stop the quiz

    snippets = [s for s in snippets if s.text.strip()][:3]
    if not snippets:
        return Evidence(label="unverified", note="Nothing found in the chosen sources.")
    return Evidence(label="source-backed", snippets=snippets, note="")


def question_entities(question: str) -> set[str]:
    """Proper nouns and numbers in the question: the things a page must mention."""
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]+", question or "")
    entities = set()
    for index, word in enumerate(words):
        if word[:1].isupper() and word.lower() not in {
            "what", "which", "when", "where", "who", "why", "how", "describe",
            "explain", "identify", "detail", "discuss", "list", "name", "give",
            "state", "compare", "the", "a", "an", "in", "of", "and", "or", "is",
            "did", "was", "were", "do", "does", "define", "summarise", "summarize",
            "outline", "calculate", "show",
        }:
            entities.add(word.lower())
    for number in re.findall(r"\d{3,4}", question or ""):
        entities.add(number)
    return entities


_LIST_PAGE = re.compile(r"^(list of|timeline of|outline of|index of|glossary of)\b", re.I)


def relates_to_question(snippet: Snippet, question: str, facts: list[str] | None = None) -> bool:
    """
    Does this page actually answer this question, or is it just nearby?

    Wikipedia search happily returns "Fall of Constantinople" for a question
    about a language, because both mention Byzantium. A page counts only when:
      * it is not a list or index page (those mention everything and explain nothing),
      * its title names a distinctive word from the question,
      * and the key facts appear in its text.
    """
    if _LIST_PAGE.match(snippet.title or ""):
        return False
    entities = question_entities(question)
    title = snippet.title.lower()
    blob = (snippet.title + " " + snippet.text).lower()
    distinctive = {e for e in entities if e.isalpha() and len(e) > 4}
    if distinctive and not any(entity in title for entity in distinctive):
        return False
    # If the question names several proper things, the page must name the main
    # one. "Fourth Crusade" landing on "Fall of Constantinople" is exactly the
    # mismatch this catches, since that title contains neither word.
    multi = {e for e in distinctive if " " not in e}
    if len(multi) >= 2:
        covered = sum(1 for entity in multi if entity in title)
        if covered == 0:
            return False
    if not entities:
        return True
    if not any(entity in blob for entity in entities):
        return False
    if facts and not facts_supported(facts, [snippet], question):
        return False
    # A year in the question that the page does not mention is a strong signal
    # the page is about a different event (e.g. 1204 question answered with 1453).
    for year in re.findall(r"\b(1[0-9]{3}|20[0-9]{2})\b", question):
        if year not in blob:
            return False
    return True


def facts_supported(
    facts: list[str], snippets: list[Snippet], question: str = ""
) -> bool:
    """
    Are the key facts actually present in the evidence?

    This is what stops a model claiming a fact is "verified" when the source
    never said it. A fact that only repeats words from the question does not
    count either, or a wrong answer echoing the question would score.
    """
    if not facts or not snippets:
        return False
    blob = " ".join(s.text for s in snippets).lower()
    question_words = _note_words(question)
    supported = 0
    for fact in facts:
        words = _note_words(fact)
        if not words:
            continue
        distinctive = words - question_words
        check = distinctive or words
        hits = sum(1 for w in check if w in blob)
        if check and hits / len(check) >= 0.7:
            supported += 1
    return supported >= max(1, int(len(facts) * 0.5))


def best_snippet_for(facts: list[str], snippets: list[Snippet]) -> Snippet | None:
    """
    The page the key actually came from.

    The link shown to Marcus must be the page that supports the facts, not
    whichever page happened to rank first.
    """
    if not snippets:
        return None
    words = set()
    for fact in facts:
        words |= _note_words(fact)
    if not words:
        return snippets[0]

    def score(snippet: Snippet) -> float:
        text = snippet.text.lower()
        return sum(1 for w in words if w in text) / max(1, len(words))

    return max(snippets, key=score)
