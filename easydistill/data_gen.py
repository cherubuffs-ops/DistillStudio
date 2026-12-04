"""
Turn book chunks into assistant-style question/answer training data.

Why this exists: fine-tuning on raw book text teaches the model to *continue a
book*. That overwrote its "I answer questions" behaviour and made it worse at
everything else. Training on Q&A pairs written in the chat template keeps the
assistant behaviour while still teaching it the content.

The teacher is any OpenAI-compatible endpoint (LM Studio locally, or a cloud
API). Generation is resumable: every finished chunk is written to disk, so a
crash or a restart never loses work or re-bills you for it.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .config import DATA_DIR

QA_DIR = DATA_DIR / "qa"
QA_DIR.mkdir(parents=True, exist_ok=True)

# --- Prompt -----------------------------------------------------------------
QA_PROMPT = """Read the passage and write {n} question-and-answer pairs about it.

Rules:
- Questions must be answerable ONLY from the passage.
- Answers must be complete sentences of one to three sentences.
- Vary the questions: some factual, some about meaning or the writer's point.
- Never mention "the passage" or "the text". Ask as if quizzing a student.
- If the passage contains no useful content, return an empty list.

Passage:
\"\"\"
{text}
\"\"\"

Reply with JSON only, in exactly this shape:
{{"pairs": [{{"q": "...", "a": "..."}}]}}"""

SYSTEM_PROMPT = (
    "You write training data from books. You reply with JSON only and never "
    "add commentary."
)


# --- Data model -------------------------------------------------------------
@dataclass
class QAPair:
    question: str
    answer: str
    book: str
    chunk_id: str


@dataclass
class GenState:
    running: bool = False
    finished: bool = False
    failed: bool = False
    message: str = "Idle."
    done: int = 0
    total: int = 0
    pairs: int = 0
    errors: int = 0
    started: float = 0.0
    elapsed: float = 0.0
    log: list[str] = field(default_factory=list)


# --- Helpers ----------------------------------------------------------------
_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def _extract_json(raw: str) -> dict | None:
    """Pull a JSON object out of a model reply, tolerating fences and prose."""
    if not raw:
        return None
    text = raw.strip()
    fence = _JSON_FENCE.search(text)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


def _cache_path(book: str, chunk_id: str) -> Path:
    key = hashlib.sha1(f"{book}::{chunk_id}".encode("utf-8")).hexdigest()[:20]
    return QA_DIR / f"{key}.json"


def _load_cached(book: str, chunk_id: str) -> list[dict] | None:
    p = _cache_path(book, chunk_id)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("pairs", [])
    except Exception:
        return None


def _save_cached(book: str, chunk_id: str, pairs: list[dict]) -> None:
    p = _cache_path(book, chunk_id)
    p.write_text(
        json.dumps({"book": book, "chunk_id": chunk_id, "pairs": pairs}, indent=2),
        encoding="utf-8",
    )


def count_cached() -> int:
    return len(list(QA_DIR.glob("*.json")))


# --- Teacher client ---------------------------------------------------------
class Teacher:
    """OpenAI-compatible client with the quirks of reasoning models handled."""

    def __init__(self, base_url: str, model: str, api_key: str = "") -> None:
        from openai import OpenAI

        self.base_url = base_url.rstrip("/")
        self.model = model
        self._client = OpenAI(
            base_url=self.base_url,
            api_key=api_key or "not-needed",
            timeout=180.0,
            max_retries=2,
        )

    def list_models(self) -> list[str]:
        return [m.id for m in self._client.models.list().data]

    def ask(self, prompt: str, max_tokens: int = 1600) -> tuple[str, str]:
        """
        Send one prompt. Returns (content, finish_reason).

        reasoning_effort="none" is essential: Qwen3-class models otherwise spend
        the entire token budget on hidden reasoning and return an empty string
        with finish_reason="length".
        """
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.8,
            top_p=0.95,
            max_tokens=max_tokens,
            extra_body={"reasoning_effort": "none"},
        )
        choice = resp.choices[0]
        content = (choice.message.content or "").strip()
        return content, (choice.finish_reason or "")


# --- Generation job ---------------------------------------------------------
class QAJob:
    """Runs Q&A generation on a background thread with live progress."""

    def __init__(self) -> None:
        self.state = GenState()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    @property
    def running(self) -> bool:
        return self.state.running

    def stop(self) -> None:
        self._stop.set()
        self.state.message = "Stopping after the current chunk..."

    def start(
        self,
        chunks: list[dict],
        teacher: Teacher,
        pairs_per_chunk: int = 4,
        max_chunks: int = 0,
        log: Callable[[str], None] | None = None,
    ) -> None:
        if self.state.running:
            raise RuntimeError("Q&A generation is already running.")
        self.state = GenState(running=True, message="Starting...", total=min(len(chunks), max_chunks or len(chunks)))
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            args=(chunks, teacher, pairs_per_chunk, max_chunks),
            daemon=True,
        )
        self._thread.start()

    def _run(self, chunks, teacher, pairs_per_chunk, max_chunks) -> None:
        st = self.state
        st.started = time.perf_counter()
        # Skip chunks already converted - makes the job resumable for free.
        todo = [c for c in chunks if _load_cached(c["book"], str(c["chunk"])) is None]
        if max_chunks:
            todo = todo[:max_chunks]
        st.total = len(todo)
        if not todo:
            st.message = "Every chunk already has Q&A. Nothing to do."
            st.running = False
            st.finished = True
            return

        consecutive_failures = 0
        for i, chunk in enumerate(todo, 1):
            if self._stop.is_set():
                st.message = f"Stopped after {st.done} chunks."
                break

            prompt = QA_PROMPT.replace("{n}", str(pairs_per_chunk)).replace(
                "{text}", chunk["text"][:1800]
            )
            try:
                content, finish = teacher.ask(prompt)
            except Exception as exc:  # noqa: BLE001
                st.errors += 1
                consecutive_failures += 1
                st.log.append(f"{chunk['book']}: {type(exc).__name__}: {str(exc)[:120]}")
                st.message = f"Error on chunk {i}: {str(exc)[:100]}"
                if consecutive_failures >= 3:
                    st.failed = True
                    st.message = (
                        f"Stopped after 3 failures in a row. Last error: {str(exc)[:150]}"
                    )
                    break
                continue

            consecutive_failures = 0
            data = _extract_json(content)
            if data is None:
                # Truncated or unparseable: record as empty rather than retrying
                # forever, so the run still makes progress.
                st.errors += 1
                st.log.append(f"{chunk['book']}: unparseable reply (finish={finish})")
                _save_cached(chunk["book"], str(chunk["chunk"]), [])
                st.done += 1
            else:
                pairs = []
                for p in data.get("pairs", []):
                    q = str(p.get("q", "")).strip()
                    a = str(p.get("a", "")).strip()
                    if len(q) > 12 and len(a) > 20 and q.endswith("?"):
                        pairs.append({"q": q, "a": a, "book": chunk["book"]})
                _save_cached(chunk["book"], str(chunk["chunk"]), pairs)
                st.pairs += len(pairs)
                st.done += 1

            st.elapsed = time.perf_counter() - st.started
            rate = st.done / st.elapsed if st.elapsed > 0 else 0
            remaining = (st.total - st.done) / rate if rate > 0 else 0
            st.message = (
                f"{st.done}/{st.total} chunks · {st.pairs} pairs · "
                f"{rate:.1f} chunks/s · ~{remaining/60:.1f} min left"
            )

        st.running = False
        st.finished = not st.failed
        st.elapsed = time.perf_counter() - st.started
        if st.finished and not self._stop.is_set():
            st.message = f"Done. {st.pairs} Q&A pairs from {st.done} chunks."


# --- Building the training set ---------------------------------------------
def load_all_pairs() -> list[QAPair]:
    out: list[QAPair] = []
    for p in QA_DIR.glob("*.json"):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        for pair in data.get("pairs", []):
            if pair.get("q") and pair.get("a"):
                out.append(
                    QAPair(
                        question=pair["q"],
                        answer=pair["a"],
                        book=data.get("book", ""),
                        chunk_id=str(data.get("chunk_id", "")),
                    )
                )
    return out


def general_instruction_rows(limit: int = 4000, seed: int = 13) -> list[dict]:
    """
    A slice of Dolly-15k, a public human-written instruction dataset.

    Mixing ~30% of these into training is what stops the model forgetting how to
    be a helpful assistant while it absorbs the library.
    """
    try:
        from datasets import load_dataset

        ds = load_dataset("databricks/databricks-dolly-15k", split="train")
        rows = []
        for ex in ds:
            instruction = (ex.get("instruction") or "").strip()
            response = (ex.get("response") or "").strip()
            context = (ex.get("context") or "").strip()
            if len(instruction) < 8 or len(response) < 20:
                continue
            if context:
                instruction = f"{instruction}\n\nContext:\n{context[:1200]}"
            rows.append({"instruction": instruction, "response": response})

        rng = random.Random(seed)
        rng.shuffle(rows)
        return rows[:limit]
    except Exception:
        # Offline or blocked: training must still work, just without the mix.
        return []


def build_training_rows(
    qa_pairs: list[QAPair],
    general_rows: list[dict],
    system_prompt: str,
    general_fraction: float = 0.3,
) -> list[dict]:
    """
    Interleave library Q&A with general instruction data in chat format.

    general_fraction is the share of the final dataset that is general data,
    so 0.3 means roughly 30% general / 70% library.
    """
    lib_rows = [
        {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": p.question},
                {"role": "assistant", "content": p.answer},
            ]
        }
        for p in qa_pairs
    ]

    gen_rows = [
        {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": g["instruction"]},
                {"role": "assistant", "content": g["response"]},
            ]
        }
        for g in general_rows
    ]

    if not gen_rows or general_fraction <= 0:
        return lib_rows
    if not lib_rows:
        return gen_rows

    # Solve for how many general rows to keep so they are `fraction` of total.
    target = int(len(lib_rows) * general_fraction / (1.0 - general_fraction))
    gen_rows = gen_rows[: max(1, target)]

    combined = lib_rows + gen_rows
    random.Random(7).shuffle(combined)
    return combined
