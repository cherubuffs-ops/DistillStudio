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

from . import curriculum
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
    reasoning: str = ""
    topic: str = ""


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
    return _loads_object(text)


def _loads_object(text: str) -> dict | None:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    blob = text[start : end + 1]
    try:
        data = json.loads(blob)
    except json.JSONDecodeError:
        cleaned = (
            blob.replace("\u201c", '"')
            .replace("\u201d", '"')
            .replace("\u2018", "'")
            .replace("\u2019", "'")
        )
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            return None
    return data if isinstance(data, dict) else None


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
@dataclass
class TeacherReply:
    content: str
    finish_reason: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


def normalize_teacher_url(url: str) -> str:
    """
    Make a teacher address usable without Marcus having to know about /v1.

    People type "http://127.0.0.1:1234" because that is what LM Studio shows.
    The OpenAI-compatible endpoint lives at /v1, so add it when it is missing.
    """
    text = (url or "").strip().rstrip("/")
    if not text:
        return text
    if not text.startswith(("http://", "https://")):
        text = "http://" + text
    lowered = text.lower()
    if "/v1" in lowered or lowered.endswith("/v1/"):
        return text
    # Some servers expose /api or another path already; leave those alone.
    if re.search(r"/(api|openai|compatible)(/|$)", lowered):
        return text
    return text + "/v1"


class Teacher:
    """OpenAI-compatible client with the quirks of reasoning models handled."""

    def __init__(self, base_url: str, model: str, api_key: str = "", timeout: float = 180.0) -> None:
        from openai import OpenAI

        self.base_url = normalize_teacher_url(base_url)
        self.model = model
        # Filled in by ask_full so callers using ask() can still bill the call.
        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0
        self.last_seconds = 0.0
        # Set once a provider has rejected reasoning_effort="none".
        self._no_reasoning_flag = False
        self._client = OpenAI(
            base_url=self.base_url,
            api_key=api_key or "not-needed",
            timeout=timeout,
            max_retries=1,
        )

    def list_models(self) -> list[str]:
        return [m.id for m in self._client.models.list().data]

    def ask(
        self,
        prompt: str,
        max_tokens: int = 1600,
        temperature: float = 0.8,
        system: str | None = None,
    ) -> tuple[str, str]:
        """
        Send one prompt. Returns (content, finish_reason).

        reasoning_effort="none" is essential: Qwen3-class models otherwise spend
        the entire token budget on hidden reasoning and return an empty string
        with finish_reason="length".
        """
        reply = self.ask_full(
            prompt, max_tokens=max_tokens, temperature=temperature, system=system
        )
        return reply.content, reply.finish_reason

    def ask_full(
        self,
        prompt: str,
        max_tokens: int = 1600,
        temperature: float = 0.8,
        system: str | None = None,
        stream: bool = True,
    ) -> TeacherReply:
        """
        One completion. Streamed by default so a slow local model is not cut
        off mid-reply, which happened with a plain timeout.
        """
        started = time.perf_counter()
        if stream:
            reply = self._ask_streamed(prompt, max_tokens, temperature, system, started)
            if reply is not None:
                return reply
            # A server that cannot stream falls back to a normal call.
        return self._ask_plain(prompt, max_tokens, temperature, system, started)

    def _payload(self, prompt: str, max_tokens: int, temperature: float, system: str | None) -> dict:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system or SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "top_p": 0.95,
            "max_tokens": max_tokens,
        }
        # reasoning_effort="none" stops a reasoning model burning its whole budget
        # on hidden thinking (§8.7). Some providers reject the value outright
        # (xAI answers "This model does not support reasoning_effort value none"),
        # so it is only sent while this server has not objected.
        if not self._no_reasoning_flag:
            payload["extra_body"] = {"reasoning_effort": "none"}
        return payload

    def _is_reasoning_flag_error(self, exc: Exception) -> bool:
        # The OpenAI client puts the server's explanation in .body, while str(exc)
        # is only "Error code: 400", so both have to be checked.
        parts = [str(exc)]
        body = getattr(exc, "body", None)
        if isinstance(body, dict):
            parts.append(json.dumps(body))
        elif body:
            parts.append(str(body))
        text = " ".join(parts).lower()
        return "reasoning_effort" in text or "reasoning effort" in text

    def _finish(self, content: str, finish: str, prompt_tokens: int, completion_tokens: int, started: float) -> TeacherReply:
        self.last_prompt_tokens = prompt_tokens
        self.last_completion_tokens = completion_tokens
        self.last_seconds = time.perf_counter() - started
        return TeacherReply(
            content=(content or "").strip(),
            finish_reason=(finish or ""),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def _ask_streamed(self, prompt, max_tokens, temperature, system, started) -> TeacherReply | None:
        try:
            stream = self._client.chat.completions.create(
                stream=True, stream_options={"include_usage": True},
                **self._payload(prompt, max_tokens, temperature, system),
            )
            finish = ""
            prompt_tokens = 0
            completion_tokens = 0
            parts: list[str] = []
            for chunk in stream:
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or prompt_tokens)
                    completion_tokens = int(getattr(usage, "completion_tokens", 0) or completion_tokens)
                for choice in getattr(chunk, "choices", []) or []:
                    delta = getattr(choice, "delta", None)
                    text = getattr(delta, "content", None) if delta else None
                    if text:
                        parts.append(text)
                    if getattr(choice, "finish_reason", None):
                        finish = choice.finish_reason
            if not parts and not finish:
                return None
            return self._finish("".join(parts), finish, prompt_tokens, completion_tokens, started)
        except Exception as exc:  # noqa: BLE001
            # Remember a refused reasoning flag so the plain fallback below does
            # not send it again, then let the caller retry without streaming.
            if self._is_reasoning_flag_error(exc):
                self._no_reasoning_flag = True
            return None

    def _ask_plain(self, prompt, max_tokens, temperature, system, started) -> TeacherReply:
        try:
            resp = self._client.chat.completions.create(
                **self._payload(prompt, max_tokens, temperature, system)
            )
        except Exception as exc:  # noqa: BLE001
            if self._no_reasoning_flag or not self._is_reasoning_flag_error(exc):
                raise
            # The provider does not accept the flag. Remember that and retry once.
            self._no_reasoning_flag = True
            resp = self._client.chat.completions.create(
                **self._payload(prompt, max_tokens, temperature, system)
            )
        choice = resp.choices[0]
        usage = getattr(resp, "usage", None)
        return self._finish(
            choice.message.content or "",
            choice.finish_reason or "",
            int(getattr(usage, "prompt_tokens", 0) or 0),
            int(getattr(usage, "completion_tokens", 0) or 0),
            started,
        )

    @property
    def tokens_per_second(self) -> float:
        """Rough speed of the last call, for the 'this is slow' tip."""
        if self.last_seconds <= 0 or self.last_completion_tokens <= 0:
            return 0.0
        return self.last_completion_tokens / self.last_seconds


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
                        reasoning=str(pair.get("reasoning") or ""),
                        topic=str(data.get("topic") or ""),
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


def assistant_text(pair: QAPair) -> str:
    """Answer text used for training. Topic pairs include the reasoning steps."""
    if pair.reasoning.strip():
        return f"{pair.reasoning.strip()}\n\nFinal answer: {pair.answer.strip()}"
    return pair.answer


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
                {"role": "assistant", "content": assistant_text(p)},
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


# --- Topic distillation (no books required) ---------------------------------
TOPIC_DIR = DATA_DIR / "topics"
TOPIC_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class TopicGenResult:
    topic: str
    total_pairs: int
    new_pairs: int
    attempts: int
    failures: int
    subtopics: list[str]
    message: str
    stopped: bool = False
    elapsed: float = 0.0

    @property
    def failure_rate(self) -> float:
        if self.attempts <= 0:
            return 0.0
        return self.failures / self.attempts


@dataclass
class TopicState:
    running: bool = False
    failed: bool = False
    message: str = "Idle."
    new_pairs: int = 0
    pairs: int = 0
    attempts: int = 0
    failures: int = 0


def topic_folder(topic: str, root: Path | None = None) -> Path:
    folder = (root or TOPIC_DIR) / curriculum.topic_slug(topic)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def held_out_question_keys(topic: str, eval_root: Path | None = None) -> set[str]:
    """Question keys reserved for the before/after test. Training must skip them."""
    from .config import EVAL_DIR

    path = (eval_root or EVAL_DIR) / curriculum.topic_slug(topic) / "testset.json"
    if not path.exists():
        return set()
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return set()
    keys: set[str] = set()
    for row in rows:
        if row.get("group", "topic") == "general":
            continue
        key = curriculum.question_key(str(row.get("question") or ""))
        if key:
            keys.add(key)
    return keys


def load_topic_pairs(
    topic: str,
    root: Path | None = None,
    eval_root: Path | None = None,
) -> list[QAPair]:
    """Questions saved for this topic only. Held-out test questions are left out."""
    folder = topic_folder(topic, root)
    banned = held_out_question_keys(topic, eval_root)
    seen: set[str] = set()
    out: list[QAPair] = []
    for path in sorted(folder.glob("*.json")):
        if path.name == "outline.json":
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if data.get("topic") and curriculum.question_key(str(data["topic"])) != curriculum.question_key(topic):
            continue
        subtopic = str(data.get("subtopic") or "")
        for raw in data.get("pairs") or []:
            item = curriculum.accept_pair(raw, seen)
            if not item or curriculum.question_key(item["q"]) in banned:
                continue
            out.append(
                QAPair(
                    question=item["q"],
                    answer=item["a"],
                    book="",
                    chunk_id=subtopic,
                    reasoning=item["reasoning"],
                    topic=topic.strip(),
                )
            )
    return out


def _save_topic_batch(folder: Path, topic: str, subtopic: str, pairs: list[dict]) -> None:
    if not pairs:
        return
    key = hashlib.sha1(
        f"{topic}::{subtopic}::{time.time()}::{pairs[0]['q']}".encode("utf-8")
    ).hexdigest()[:16]
    payload = {"topic": topic, "subtopic": subtopic, "pairs": pairs}
    (folder / f"{key}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _read_outline(folder: Path) -> list[dict]:
    path = folder / "outline.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    return curriculum.parse_outline(data if isinstance(data, dict) else None)


def _write_outline(folder: Path, topic: str, subtopics: list[dict]) -> None:
    (folder / "outline.json").write_text(
        json.dumps({"topic": topic, "subtopics": subtopics}, indent=2),
        encoding="utf-8",
    )


def _progress(callback: Callable[[str], None] | None, message: str) -> None:
    if callback:
        callback(message)


def teacher_call(teacher, prompt: str, max_tokens: int, temperature: float, system: str, budget=None):
    """One teacher call. finish_reason 'cap' means the call was not sent."""
    if budget is not None and not budget.allow(prompt, max_tokens):
        return TeacherReply("", "cap", 0, 0)
    if hasattr(teacher, "ask_full"):
        reply = teacher.ask_full(
            prompt, max_tokens=max_tokens, temperature=temperature, system=system
        )
    else:
        content, finish = teacher.ask(
            prompt, max_tokens=max_tokens, temperature=temperature, system=system
        )
        reply = TeacherReply(content, finish, 0, 0)
    if budget is not None and reply.finish_reason != "cap":
        budget.add(reply.prompt_tokens, reply.completion_tokens)
    return reply


def _ask_outline(teacher: Teacher, topic: str, count: int, reference: str, budget=None) -> tuple[list[dict] | None, str]:
    """One outline call. None means the reply was empty, truncated, unreadable, or over budget."""
    from . import curriculum as _curriculum

    prompt = _curriculum.outline_prompt(topic, count, reference)
    reply = teacher_call(
        teacher, prompt, 1400, 0.3, _curriculum.TOPIC_SYSTEM, budget
    )
    if reply.finish_reason == "cap":
        return None, "cap"
    content, finish = reply.content, reply.finish_reason
    if not content or finish == "length":
        return None, "truncated" if finish == "length" else "empty"
    data = _extract_json(content)
    subtopics = _curriculum.parse_outline(data)
    if not subtopics:
        return None, "unparseable"
    return subtopics, "ok"


def _ask_pairs(
    teacher: Teacher,
    topic: str,
    subtopic: dict,
    count: int,
    reference: str,
    avoid: list[str],
    seen: set[str],
    max_tokens: int,
    budget=None,
) -> tuple[list[dict] | None, str]:
    """One question call. None means the reply was rejected as a whole."""
    from . import curriculum as _curriculum

    prompt = _curriculum.pair_prompt(
        topic, subtopic["title"], subtopic["focus"], count, reference, avoid
    )
    reply = teacher_call(teacher, prompt, max_tokens, 0.5, _curriculum.TOPIC_SYSTEM, budget)
    if reply.finish_reason == "cap":
        return None, "cap"
    content, finish = reply.content, reply.finish_reason
    if not content or finish == "length":
        return None, "truncated" if finish == "length" else "empty"
    data = _extract_json(content)
    if data is None:
        return None, "unparseable"
    return _curriculum.pairs_from_payload(data, seen), "ok"


def generate_topic_pairs(
    teacher: Teacher,
    topic: str,
    target_pairs: int = 200,
    reference_chunks: list[dict] | None = None,
    out_root: Path | None = None,
    stop_event: threading.Event | None = None,
    on_progress: Callable[[str], None] | None = None,
    pairs_per_call: int = 6,
    subtopic_count: int | None = None,
    budget=None,
) -> TopicGenResult:
    """
    Write question + reasoning + answer items for a topic.

    reference_chunks is optional. Pass an empty list (the default) to distill
    from the topic alone. This function does not read the book library.
    """
    from . import curriculum as _curriculum

    topic = (topic or "").strip()
    if not topic:
        raise ValueError("A topic is required. Books are optional and are not required.")

    started = time.perf_counter()
    folder = topic_folder(topic, out_root)
    reference = _curriculum.reference_block(reference_chunks)
    target = max(1, int(target_pairs))
    per_call = max(1, int(pairs_per_call))

    def stopped_result(message: str, attempts: int, failures: int, subtopics: list[dict], before: int) -> TopicGenResult:
        total = len(load_topic_pairs(topic, out_root))
        return TopicGenResult(
            topic=topic,
            total_pairs=total,
            new_pairs=max(0, total - before),
            attempts=attempts,
            failures=failures,
            subtopics=[s["title"] for s in subtopics],
            message=message,
            stopped=True,
            elapsed=time.perf_counter() - started,
        )

    before = len(load_topic_pairs(topic, out_root))
    subtopics = _read_outline(folder)
    attempts = 0
    failures = 0
    if subtopic_count:
        want = max(1, int(subtopic_count))
        minimum = 1
    else:
        want = min(24, max(12, (target + per_call - 1) // max(per_call, 1)))
        minimum = min(8, want)

    if len(subtopics) < minimum:
        outline_error = "the teacher did not return a curriculum"
        best: list[dict] = list(subtopics)
        for _ in range(3):
            if stop_event is not None and stop_event.is_set():
                return stopped_result("Stopped before planning the topic.", attempts, failures, [], before)
            _progress(on_progress, f"Planning subtopics for {topic}...")
            try:
                found, reason = _ask_outline(teacher, topic, want, reference, budget)
            except Exception as exc:  # noqa: BLE001
                found, reason = None, str(exc)[:160]
            if reason == "cap":
                return stopped_result(
                    f"Stopped before planning: the next teacher call would pass the "
                    f"${budget.cap_usd:.2f} cap. ${budget.spent:.4f} has been spent. "
                    f"Questions already saved were kept.",
                    attempts, failures, [], before,
                )
            if found and len(found) > len(best):
                best = found
            if found and len(found) >= minimum:
                best = found
                break
            outline_error = reason if not found else "the curriculum was too short"
        if not best:
            raise RuntimeError(
                f"Could not plan subtopics for {topic} after 3 tries. Last problem: {outline_error}."
            )
        subtopics = best
        _write_outline(folder, topic, subtopics)

    seen = { _curriculum.question_key(p.question) for p in load_topic_pairs(topic, out_root) }
    seen |= held_out_question_keys(topic)
    consecutive_failures = 0
    last_problem = ""

    for _pass in range(6):
        if len(load_topic_pairs(topic, out_root)) >= target:
            break
        for subtopic in subtopics:
            if stop_event is not None and stop_event.is_set():
                return stopped_result(
                    f"Stopped. {len(load_topic_pairs(topic, out_root))} questions saved for {topic}.",
                    attempts, failures, subtopics, before,
                )
            if len(load_topic_pairs(topic, out_root)) >= target:
                break

            loaded = load_topic_pairs(topic, out_root)
            avoid = [p.question for p in loaded[-12:]]
            have = len(loaded)
            _progress(
                on_progress,
                f"{have}/{target} questions · writing “{subtopic['title']}”",
            )
            batch, call_attempts, call_failures, problem = _call_pairs_with_retry(
                teacher, topic, subtopic, per_call, reference, avoid, seen, budget
            )
            if problem == "cap":
                total = len(load_topic_pairs(topic, out_root))
                cap = getattr(budget, "cap_usd", 0.0)
                spent = getattr(budget, "spent", 0.0)
                return TopicGenResult(
                    topic=topic,
                    total_pairs=total,
                    new_pairs=max(0, total - before),
                    attempts=attempts,
                    failures=failures,
                    subtopics=[s["title"] for s in subtopics],
                    message=(
                        f"Stopped: the next teacher call would pass the ${cap:.2f} cap. "
                        f"${spent:.4f} spent. {total} questions were saved."
                    ),
                    stopped=True,
                    elapsed=time.perf_counter() - started,
                )
            attempts += call_attempts
            failures += call_failures
            if batch is None:
                consecutive_failures += 1
                last_problem = problem or "unreadable reply"
                if consecutive_failures >= 3:
                    total = len(load_topic_pairs(topic, out_root))
                    return TopicGenResult(
                        topic=topic,
                        total_pairs=total,
                        new_pairs=max(0, total - before),
                        attempts=attempts,
                        failures=failures,
                        subtopics=[s["title"] for s in subtopics],
                        message=(
                            f"Stopped after 3 unreadable replies in a row while writing "
                            f"“{subtopic['title']}”. {total} questions were saved. "
                            f"Last problem: {last_problem}."
                        ),
                        stopped=True,
                        elapsed=time.perf_counter() - started,
                    )
                continue

            consecutive_failures = 0
            _save_topic_batch(folder, topic, subtopic["title"], batch)

    total = len(load_topic_pairs(topic, out_root))
    new_pairs = max(0, total - before)
    rate = (failures / attempts) if attempts else 0.0
    message = (
        f"Done. {total} questions on {topic} "
        f"({new_pairs} new). {failures} of {attempts} replies could not be read "
        f"({rate:.1%})."
    )
    return TopicGenResult(
        topic=topic,
        total_pairs=total,
        new_pairs=new_pairs,
        attempts=attempts,
        failures=failures,
        subtopics=[s["title"] for s in subtopics],
        message=message,
        stopped=False,
        elapsed=time.perf_counter() - started,
    )


def _call_pairs_with_retry(
    teacher: Teacher,
    topic: str,
    subtopic: dict,
    count: int,
    reference: str,
    avoid: list[str],
    seen: set[str],
    budget=None,
) -> tuple[list[dict] | None, int, int, str]:
    """
    Ask once. On an empty, truncated, or unreadable reply, ask once more for
    fewer questions.

    Returns (pairs or None, attempts, failures, problem).
    A reply that parses but contains only duplicates is an empty list, with
    one attempt and zero failures. That is not a parse failure.
    """
    try:
        batch, reason = _ask_pairs(
            teacher, topic, subtopic, count, reference, avoid, seen, max_tokens=2800, budget=budget
        )
    except Exception as exc:  # noqa: BLE001
        batch, reason = None, str(exc)[:160]
    if reason == "cap":
        return None, 0, 0, "cap"
    if batch is not None:
        return batch, 1, 0, ""

    try:
        retry, retry_reason = _ask_pairs(
            teacher,
            topic,
            subtopic,
            max(2, count // 2),
            reference,
            avoid,
            seen,
            # The retry asks for fewer questions, so it must not ask for a bigger
            # reply than the first attempt; that would push past the window.
            max_tokens=2800,
            budget=budget,
        )
    except Exception as exc:  # noqa: BLE001
        return None, 2, 2, str(exc)[:160]
    if retry_reason == "cap":
        return None, 1, 0, "cap"
    if retry is None:
        return None, 2, 2, retry_reason or reason
    return retry, 2, 1, ""


class TopicJob:
    """Background wrapper so the Distill screen can show live progress."""

    def __init__(self) -> None:
        self.state = TopicState()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    @property
    def running(self) -> bool:
        return self.state.running

    def stop(self) -> None:
        self._stop.set()
        self.state.message = "Stopping after the current question batch..."

    def start(
        self,
        teacher: Teacher,
        topic: str,
        target_pairs: int = 200,
        reference_chunks: list[dict] | None = None,
        out_root: Path | None = None,
        budget=None,
    ) -> None:
        if self.state.running:
            raise RuntimeError("Topic generation is already running.")
        self.state = TopicState(running=True, message=f"Starting {topic}...")
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            args=(teacher, topic, target_pairs, reference_chunks, out_root, budget),
            daemon=True,
        )
        self._thread.start()

    def _run(self, teacher, topic, target_pairs, reference_chunks, out_root, budget) -> None:
        def _on_progress(message: str) -> None:
            self.state.message = message

        try:
            result = generate_topic_pairs(
                teacher,
                topic,
                target_pairs=target_pairs,
                reference_chunks=reference_chunks,
                out_root=out_root,
                stop_event=self._stop,
                on_progress=_on_progress,
                budget=budget,
            )
            self.state.new_pairs = result.new_pairs
            self.state.pairs = result.total_pairs
            self.state.attempts = result.attempts
            self.state.failures = result.failures
            self.state.failed = bool(result.stopped and result.total_pairs == 0)
            self.state.message = result.message
        except Exception as exc:  # noqa: BLE001
            self.state.failed = True
            self.state.message = str(exc)
        finally:
            self.state.running = False
