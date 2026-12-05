"""
Local web server for DistillStudio.

Bound to 127.0.0.1 only. The Gradio app stays available with --gradio.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from distillstudio import config  # noqa: E402
from distillstudio.gpu import GpuMonitor  # noqa: E402

WEB = ROOT / "web"
# Telemetry is off. It is built for OpenTelemetry exporters, which this app does
# not use, and a version mismatch in those optional packages turns every request
# into a 500. FastAPI takes a settings mapping here, not a plain False.
app = FastAPI(
    title="DistillStudio",
    telemetry={"tracing": False, "metrics": False, "logs": False},
)


@app.exception_handler(Exception)
async def _friendly_error(request, exc: Exception):  # noqa: ANN001
    """
    Never show a traceback in the browser.

    A person using this app should see a sentence they can act on, not a stack
    trace. The full detail is printed to the console window for debugging.
    """
    import traceback

    from fastapi.responses import JSONResponse

    traceback.print_exc()
    return JSONResponse(
        status_code=500,
        content={
            "ok": False,
            "message": (
                "Something went wrong inside DistillStudio. The console window has the "
                f"details. Last error: {type(exc).__name__}: {str(exc)[:200]}"
            ),
        },
    )


@app.exception_handler(422)
async def _friendly_validation(request, exc: Exception):  # noqa: ANN001
    from fastapi.responses import JSONResponse

    return JSONResponse(
        status_code=422,
        content={
            "ok": False,
            "message": (
                "The app sent a request it could not understand. Reload the page and "
                "try again; if it keeps happening, the screen is out of date."
            ),
        },
    )


@app.middleware("http")
async def _catch_bad_requests(request, call_next):  # noqa: ANN001
    """
    Turn a malformed request into a readable message.

    FastAPI's default answer is a nested validation blob, which is useless to
    someone reading it in a browser.
    """
    response = await call_next(request)
    if response.status_code == 422:
        from fastapi.responses import JSONResponse

        return JSONResponse(
            status_code=422,
            content={
                "ok": False,
                "message": (
                    "The app sent a request it could not understand. Reload the page and "
                    "try again; if it keeps happening, the screen is out of date."
                ),
            },
        )
    return response


@app.on_event("startup")
def _reconcile_runs() -> None:
    """A run marked running from a previous process can never finish."""
    from distillstudio import runs

    try:
        runs.reconcile()
    except Exception:
        pass
GPU = GpuMonitor()
# The job this server process is running, if any. Created fresh for every run
# that starts after the previous one finished: reusing a finished job meant its
# state (the old topic, old scores, old stages) was handed to the next run, so a
# new topic showed the previous run's numbers and the run could not be started.
_JOB = None


def _job(fresh: bool = False):
    global _JOB
    from distillstudio.distill import DistillJob

    if fresh or _JOB is None:
        _JOB = DistillJob()
    return _JOB


class RunRequest(BaseModel):
    topic: str
    student: str
    student_repo: str = ""
    teacher_url: str = "http://127.0.0.1:1234/v1"
    teacher_model: str = ""
    api_key: str = ""
    cap_usd: float = 2.0
    pairs: int = 200
    preferences: bool = False
    rounds: int = 1
    epochs: float = 1.0
    lr: float = 2e-5
    use_reference: bool = False
    skip_review: bool = False
    parent_model: str = ""


def _public_settings() -> dict:
    from distillstudio import __version__

    saved = config.load_settings()
    return {
        # Single source of truth is distillstudio/__init__.py; the page shows it
        # so a user can tell which release they are running.
        "version": __version__,
        "teacher_url": saved.get("coach_base_url") or "http://127.0.0.1:1234/v1",
        "teacher_model": saved.get("coach_model") or "",
        "has_key": bool(saved.get("coach_api_key")),
        "student": saved.get("last_model") or "Qwen2.5-1.5B-Instruct",
        "students": [name for name in config.MODELS if name != "Custom Hugging Face model"],
        "price_table": saved.get("price_table") or config.DEFAULT_SETTINGS["price_table"],
        "fact_sources": saved.get("fact_sources") or {"mode": "wikipedia", "wikipedia": True, "sites": [], "notes_folder": ""},
        "grader": {
            "mode": (saved.get("grader") or {}).get("mode", "same"),
            "url": (saved.get("grader") or {}).get("url", ""),
            "model": (saved.get("grader") or {}).get("model", ""),
            "has_key": bool((saved.get("grader") or {}).get("api_key")),
        },
    }


@app.get("/")
def index() -> FileResponse:
    # The page is served with no-store so an app update is picked up immediately.
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/settings")
def settings() -> dict:
    return _public_settings()


class SettingsUpdate(BaseModel):
    teacher_url: str | None = None
    teacher_model: str | None = None
    api_key: str | None = None
    student: str | None = None
    price_table: dict[str, dict[str, float]] | None = None
    fact_sources: dict | None = None
    grader: dict | None = None


@app.post("/api/settings")
def save_settings(body: SettingsUpdate) -> dict:
    """
    Save teacher settings and price rows.

    The API key is only written when a new one is typed, so opening Settings
    and pressing Save never wipes a key that was already stored.
    """
    updates: dict = {}
    if body.teacher_url is not None:
        url = body.teacher_url.strip()
        if url and not url.startswith(("http://", "https://")):
            return {"ok": False, "message": "The teacher address must start with http:// or https://."}
        updates["coach_base_url"] = url
    if body.teacher_model is not None:
        updates["coach_model"] = body.teacher_model.strip()
    if body.student:
        chosen = body.student.strip()
        if chosen not in config.MODELS:
            return {"ok": False, "message": "Pick a student model from the list."}
        updates["last_model"] = chosen
    if body.api_key:
        updates["coach_api_key"] = body.api_key.strip()

    if body.price_table:
        table = dict(config.load_settings().get("price_table") or {})
        for name, row in body.price_table.items():
            clean = name.strip()
            if not clean:
                continue
            prompt = float(row.get("prompt", 0) or 0)
            completion = float(row.get("completion", 0) or 0)
            if prompt < 0 or completion < 0:
                return {"ok": False, "message": "Prices cannot be negative."}
            table[clean] = {"prompt": prompt, "completion": completion}
        updates["price_table"] = table

    if body.fact_sources is not None:
        current = dict(config.load_settings().get("fact_sources") or {})
        current.update(body.fact_sources or {})
        mode = str(current.get("mode") or "wikipedia")
        if mode not in {"wikipedia", "mixed", "notes", "off"}:
            mode = "wikipedia"
        current["mode"] = mode
        current["wikipedia"] = bool(current.get("wikipedia", True))
        sites = current.get("sites") or []
        current["sites"] = [str(s).strip() for s in sites if str(s).strip()][:10]
        updates["fact_sources"] = current

    if body.grader is not None:
        current = dict(config.load_settings().get("grader") or {})
        current.update(body.grader or {})
        current["mode"] = "separate" if str(current.get("mode")) == "separate" else "same"
        updates["grader"] = current

    config.save_settings(updates)
    return {"ok": True, "settings": _public_settings()}


@app.post("/api/settings/price/remove")
def remove_price(body: dict) -> dict:
    """Delete one price row, so a wrong or stale price cannot linger."""
    name = str(body.get("name") or "").strip()
    if not name:
        return {"ok": False, "message": "Type the model name you want to remove."}
    if name.lower() == "local":
        return {"ok": False, "message": "The local price row is built in and cannot be removed."}
    table = dict(config.load_settings().get("price_table") or {})
    if name not in table:
        return {"ok": False, "message": f"There is no saved price for {name}."}
    table.pop(name, None)
    config.save_settings({"price_table": table})
    return {"ok": True, "settings": _public_settings()}


@app.get("/api/prices")
def prices() -> dict:
    """
    The price table plus where the numbers came from.

    The table is the merged view: official defaults with any price the user has
    edited on top.
    """
    from distillstudio import budget, pricing

    table = budget.load_price_table()
    return {
        "checked_on": pricing.PRICES_CHECKED_ON,
        "sources": [{"name": name, "url": url} for name, url in pricing.PRICE_SOURCES],
        "disclaimer": pricing.DISCLAIMER,
        "price_table": {
            name: {"prompt": rates[0], "completion": rates[1]}
            for name, rates in sorted(table.items())
            if name != "local"
        },
        "local_free": True,
    }


@app.get("/api/models")
def models() -> dict:
    """What this PC already has, and whether each one can be trained here."""
    from distillstudio import catalog

    inventory = catalog.scan_all()
    return {
        "sources": inventory.sources,
        "trainable": [
            {
                "name": m.name,
                "source": m.source,
                "params_b": m.params_b,
                "repo": m.repo,
                "note": m.note,
                "size_gb": m.size_gb,
            }
            for m in inventory.trainable()
        ],
        "unavailable": [
            {"name": m.name, "params_b": m.params_b, "note": m.note}
            for m in inventory.models
            if not m.trainable
        ],
        "max_trainable_b": catalog.MAX_TRAINABLE_B,
    }


def _sync_teacher_kind() -> None:
    """
    Teach the GPU panel what kind of teacher the current run has.

    The run sets this itself while it is live. After a restart the live flag is
    gone, so restore it from the saved run; otherwise the panel would call a
    stray LM Studio model "the teacher" until the next run started.

    Records written before this existed have no flag and no URL, so fall back to
    the teacher's name: a model that has a cloud price is not on this PC.
    """
    from distillstudio import gpu as gpu_mod
    from distillstudio import runs

    if gpu_mod.teacher_is_local is not None:
        return
    try:
        latest = runs.latest() or {}
    except Exception:
        return
    value = latest.get("teacher_is_local")
    if value is not None:
        gpu_mod.set_teacher_kind(bool(value))
        return
    url = str(latest.get("teacher_url") or "").lower()
    if url:
        gpu_mod.set_teacher_kind(
            any(host in url for host in ("127.0.0.1", "localhost", "0.0.0.0"))
        )
        return
    name = str(latest.get("teacher") or "").strip()
    if name and name.lower() != "local":
        from distillstudio.budget import is_priced

        try:
            gpu_mod.set_teacher_kind(not is_priced(name))
        except Exception:
            return


@app.get("/api/gpu")
def gpu() -> dict:
    from distillstudio.gpu import vram_split

    _sync_teacher_kind()
    sample = GPU.sample()
    split = vram_split()
    return {
        "name": sample.name,
        "load": round(sample.util_pct, 0),
        "vram_used": round(sample.vram_used_gb, 2),
        "vram_total": round(sample.vram_total_gb, 2),
        "temp": round(sample.temp_c, 0),
        "power": round(sample.power_w, 0),
        "split": split.as_dict(),
    }


def friendly_teacher_error(exc: Exception, url: str) -> str:
    """
    Turn a raw client error into something a non-coder can act on.

    The default OpenAI client text is things like "Connection error." with no
    hint about what to do, which is the first wall a new user hits.
    """
    text = str(exc).strip().rstrip(".")
    # The OpenAI client puts the useful sentence in .body, not in str(exc), which
    # is only "Error code: 400". Without this every cloud failure read as a bare
    # status code with no explanation.
    body = getattr(exc, "body", None)
    detail = ""
    if isinstance(body, dict):
        detail = str(body.get("error") or body.get("message") or body.get("detail") or "")
    elif isinstance(body, str):
        detail = body
    detail = detail.strip().rstrip(".")
    lowered = f"{text} {detail}".lower()
    local = "127.0.0.1" in url or "localhost" in url
    if "connection" in lowered or "refused" in lowered or "timed out" in lowered:
        if local:
            return (
                "Nothing answered at that address. If you are using LM Studio, open it, "
                "load a model, and turn on the local server (Developer tab, port 1234). "
                "If you are using Ollama, run 'ollama serve'."
            )
        return (
            "Could not reach that teacher address. Check the URL and your internet "
            f"connection. Details: {text}"
        )
    if (
        "401" in text
        or "403" in text
        or "invalid api key" in lowered
        or "incorrect api key" in lowered
        or "unauthorized" in lowered
        or "invalid_api_key" in lowered
    ):
        return "The teacher rejected the API key. Paste a valid key in Settings, then press Test again."
    if "404" in text or "not found" in lowered or "does not exist" in lowered:
        return (
            "That address answered but does not know the model name. Type the model name "
            "exactly as the teacher lists it."
        )
    if "429" in text or "rate limit" in lowered:
        return "The teacher is rate limiting or out of credit. Try again later or top up the account."
    # Show the provider's own sentence when there is one: "Error code: 400" alone
    # tells a non-coder nothing they can act on.
    return f"The teacher call failed: {detail or text}"


@app.post("/api/teacher/test")
def test_teacher(body: RunRequest) -> dict:
    from distillstudio.data_gen import Teacher

    try:
        teacher = Teacher(body.teacher_url, body.teacher_model, body.api_key, timeout=20.0)
        local = _is_local_url(body.teacher_url)
        note = ""
        if not body.teacher_model:
            found = teacher.list_models()
            if not found:
                if local:
                    return {
                        "ok": False,
                        "message": (
                            "LM Studio is running but no model is loaded. Load one, then press "
                            "Test again. (Ollama users: run 'ollama serve' and pull a model first.)"
                        ),
                    }
                return {
                    "ok": False,
                    "message": (
                        "That cloud teacher answered but listed no models. Type the model "
                        "name exactly as your provider writes it, for example "
                        "'grok-4.5' or 'gpt-4o-mini'."
                    ),
                }
            teacher = Teacher(body.teacher_url, found[0], body.api_key, timeout=20.0)
            note = f" Using {found[0]}."
        content, finish = teacher.ask("Reply with the single word: ready", max_tokens=20, temperature=0)
        config.save_settings(
            {
                "coach_base_url": body.teacher_url,
                "coach_model": teacher.model,
                "coach_api_key": body.api_key,
            }
        )
        if not content:
            return {
                "ok": False,
                "model": teacher.model,
                "message": (
                    f"The teacher connected but sent nothing back. If it is a reasoning "
                    "model it may be spending its whole budget on hidden thinking; try a "
                    "non-reasoning model, or raise the reply budget."
                ),
            }
        speed = teacher.tokens_per_second
        tip = ""
        if 0 < speed < 20:
            # 4096 is the smallest context measured to work. Advising a *lower*
            # number here would break long replies, so the advice is to keep 4096
            # and shrink the model or its context only if it will not load.
            # This only makes sense for a teacher on this PC: a cloud teacher has
            # no LM Studio window to change, and telling its user to open one was
            # confusing.
            if local:
                tip = (
                    f" This is slow ({speed:.0f} tokens/sec). Keep the context at 4096 in "
                    "LM Studio; if the model will not fit, use a smaller teacher. A "
                    "1,000-question run may take hours."
                )
            else:
                tip = (
                    f" This is slow ({speed:.0f} tokens/sec) for a cloud model. "
                    "A 1,000-question run may take a while; a smaller or faster "
                    "cloud model would finish sooner."
                )
        return {
            "ok": True,
            "model": teacher.model,
            "base_url": teacher.base_url,
            "speed": round(speed, 1),
            "slow": 0 < speed < 20,
            "message": (
                f"Connected to {teacher.model}. It said: {content[:40]} ({finish}), "
                f"at about {speed:.0f} tokens/sec.{note}{tip}"
            ),
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "message": friendly_teacher_error(exc, body.teacher_url)}


@app.post("/api/runs")
def start_run(body: RunRequest) -> dict:
    topic = body.topic.strip()
    if not topic:
        return {"ok": False, "message": "Type a topic first."}
    if len(topic) < 3:
        return {
            "ok": False,
            "message": f"“{topic}” is too short. Type something like 'medieval history'.",
        }
    if not (body.student_repo or "").strip() and body.student not in config.MODELS:
        return {"ok": False, "message": "Pick a student model from the list."}
    if body.cap_usd < 0:
        return {"ok": False, "message": "The dollar cap cannot be negative."}
    # A finished job keeps its state forever, so a new run would inherit the old
    # topic, scores and graded answers. Only reuse the job object while it is
    # genuinely still working.
    job = _job()
    if job.running:
        return {"ok": False, "message": "A run is already going. Stop it first, or wait for it to finish."}
    job = _job(fresh=True)
    try:
        from distillstudio.data_gen import Teacher
        from distillstudio.distill import RoundConfig

        teacher = Teacher(body.teacher_url, body.teacher_model, body.api_key, timeout=600.0)
        if not body.teacher_model.strip():
            found = teacher.list_models()
            if not found:
                return {"ok": False, "message": "The teacher did not list any models. Open LM Studio or name a cloud model."}
            teacher = Teacher(body.teacher_url, found[0], body.api_key, timeout=600.0)
        # A cloud teacher with no price row would spend outside the cap.
        from distillstudio.budget import is_priced

        if not _is_local_url(body.teacher_url) and not is_priced(teacher.model):
            return {
                "ok": False,
                "needs_price": True,
                "model": teacher.model,
                "message": (
                    f"I don't know the price of {teacher.model}. Enter the price per 1M "
                    "tokens in Settings before starting, so the cap can protect you."
                ),
            }
        cfg = RoundConfig(
            topic=topic,
            rounds=max(1, min(12, int(body.rounds))),
            pairs_target=max(10, min(2000, int(body.pairs))),
            base_model=body.student,
            base_repo=(body.student_repo or "").strip(),
            spend_cap_usd=float(body.cap_usd),
            use_preferences=bool(body.preferences),
            use_reference=bool(body.use_reference),
            epochs=max(0.1, min(5.0, float(body.epochs))),
            learning_rate=float(body.lr),
            skip_review=bool(body.skip_review),
            parent_model=(body.parent_model or "").strip(),
        )
        if cfg.base_repo:
            # Fail here, with a readable message, rather than deep in training.
            from distillstudio import model as engine_model

            engine_model.spec_from_repo(cfg.base_repo)
        chunks = []
        if cfg.use_reference:
            from distillstudio import library

            chunks = library.library_chunks()
            if not chunks:
                return {
                    "ok": False,
                    "message": "You asked to use your books, but the library is empty.",
                }
        # For a teacher on this PC, the price is zero and should be recorded as
        # such; for a cloud teacher, the model name picks the price row.
        is_local = any(
            host in body.teacher_url.lower() for host in ("127.0.0.1", "localhost", "0.0.0.0")
        )
        job.start(cfg, teacher, chunks, "local" if is_local else teacher.model)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "message": str(exc)[:300]}
    run = {
        "topic": topic,
        "student": body.student,
        "cap_usd": body.cap_usd,
        "status": "running",
        "message": job.state.message,
    }
    config.save_settings(
        {
            "last_model": body.student,
            "coach_base_url": body.teacher_url,
            "coach_model": teacher.model,
        }
    )
    if body.api_key:
        config.save_settings({"coach_api_key": body.api_key})
    return {"ok": True, "run": run}


@app.get("/api/my-models")
def my_models_list() -> dict:
    """Saved models that can be picked as a student, plus their family tree."""
    from distillstudio import my_models

    cards = my_models.list_models()
    return {
        "models": [
            {
                "name": c.name,
                "base_repo": c.base_repo,
                "parent": c.parent,
                "version": c.version,
                "created": c.created,
                "topics": c.topics,
                "adapter": str(c.adapter_path) if c.adapter_path.exists() else "",
            }
            for c in cards
        ],
        "tree": my_models.family_tree(),
    }


@app.get("/api/quiz/{topic}")
def get_quiz(topic: str) -> dict:
    """The quiz for a topic, for the review screen."""
    from distillstudio import evaluate

    items = evaluate.load_topic_test(topic)
    if not items:
        return {"ok": False, "message": "No quiz saved for that topic yet."}
    return {"ok": True, "topic": topic, "items": [evaluate._item_dict(i) for i in items]}


class QuizEdit(BaseModel):
    topic: str
    questions: list[dict]


@app.post("/api/quiz/save")
def save_quiz(body: QuizEdit) -> dict:
    """
    Save a reviewed quiz.

    Marcus can delete questions, and paste his own. The quiz is then locked and
    reused, so every later run is scored on exactly the same questions.
    """
    from distillstudio import evaluate

    topic = (body.topic or "").strip()
    if len(topic) < 3:
        return {"ok": False, "message": "Type a topic first."}

    existing = {i.question: i for i in evaluate.load_topic_test(topic)}
    items: list[evaluate.TestItem] = []
    for raw in body.questions:
        question = str(raw.get("question") or raw.get("q") or "").strip()
        if len(question) < 8:
            continue
        answer = str(raw.get("answer") or raw.get("a") or "").strip()
        prior = existing.get(question)
        if prior is not None:
            prior.answer = answer or prior.answer
            prior.facts = [str(f).strip() for f in raw.get("facts") or [] if str(f).strip()][:3]
            prior.usable = bool(raw.get("usable", True))
            items.append(prior)
            continue
        facts = [str(f).strip() for f in raw.get("facts") or [] if str(f).strip()][:3]
        items.append(
            evaluate.TestItem(
                kind=str(raw.get("kind") or "open"),
                group=str(raw.get("group") or "topic"),
                method=str(raw.get("method") or "judge"),
                question=question,
                answer=answer,
                facts=facts,
                label=str(raw.get("label") or "unverified"),
                source_url=str(raw.get("source_url") or ""),
                source_title=str(raw.get("source_title") or ""),
                snippet=str(raw.get("snippet") or ""),
                usable=bool(raw.get("usable", True)),
                id=str(raw.get("id") or f"custom-{len(items)}"),
            )
        )
    if not any(i.group == "topic" for i in items):
        return {"ok": False, "message": "Keep at least one question."}
    if not any(i.group == "general" for i in items):
        items.extend(evaluate.GENERAL_SLICE)
    evaluate.save_topic_test(topic, items)
    return {"ok": True, "saved": len(items)}


@app.post("/api/quiz/{topic}/rewrite")
def rewrite_quiz(topic: str) -> dict:
    """Forget the saved quiz so the next run writes a fresh one."""
    from distillstudio import evaluate

    path = evaluate.topic_test_path(topic)
    if path.exists():
        path.unlink()
    return {"ok": True, "message": "The quiz was cleared. The next run writes a new one."}


def _run_percent(
    round_now: int,
    total_rounds: int,
    progress_done: int,
    progress_total: int,
    status: str,
) -> int:
    """
    How far through the whole run, as 0-100.

    Whole rounds count first; inside a round, a step that reports its own counts
    ("22 of 40 answers") refines it. Without the inner counts the bar would jump
    a whole round at a time and sit still for the ten minutes in between.
    """
    total = max(1, int(total_rounds or 1))
    done_rounds = max(0, int(round_now or 0) - 1)
    inside = 0.0
    if progress_total and progress_total > 0:
        inside = min(1.0, float(progress_done) / float(progress_total))
    else:
        # No counts for this step. Use a small fixed share rather than 0, so the
        # bar does not sit still for the whole of a long uncounted stage like
        # source grounding. It still only advances a little within the round.
        inside = 0.25
    fraction = min(1.0, (done_rounds + inside) / total)
    if status in {"done", "stopped", "failed"}:
        return 100 if status == "done" else int(round(fraction * 100))
    # Never round a running job down to 0%: that reads as "not started".
    return max(1, int(round(fraction * 100)))


@app.get("/api/runs/current")
def current_run() -> dict:
    """The live job if one exists, otherwise the most recent saved run."""
    from distillstudio import runs

    job = _JOB
    # Prefer a job this process actually created. A record left as "running" by
    # an earlier process is reconciled at startup, but never trust it over a
    # live job here.
    #
    # A finished job is only shown once. Serving it forever meant a deleted run
    # kept appearing, and the screen could not be made to forget the last one.
    if job is not None and job.running:
        state = job.state
        last = state.history[-1] if state.history else {}
        if state.running:
            status = "running"
        elif state.stopped_reason:
            status = "failed"
        elif state.awaiting_review:
            status = "review"
        elif state.complete and (job.stop_requested or any(
            "stopped" in stage.lower() for stage in state.stages
        )):
            # A run the user stopped finishes the round it was in, then ends.
            # Calling that "done" would suggest every round completed. The stop
            # flag is checked first because a clean stop leaves stopped_reason
            # empty and does not always leave the word "stopped" in a stage.
            status = "stopped"
        elif state.complete:
            status = "done"
        elif state.awaiting_review:
            status = "review"
        else:
            status = "stopped"
        return {
            "run": {
                "topic": state.topic,
                "status": status,
                "message": state.message,
                "round": state.round,
                "rounds": state.total_rounds,
                "spent_usd": round(state.spent_usd, 4),
                "pairs": state.pairs_made,
                "score": state.best_score,
                "general_score": state.general_score,
                "before": last.get("before", 0.0),
                "after": last.get("score", 0.0),
                "adapter": state.best_adapter,
                "answers": state.before_vs_after[:6],
                "stages": state.stages,
                "history": state.history,
                "error": state.stopped_reason[:400],
                # Fine-grained progress inside a long step, so the screen can
                # show a number climbing instead of one static line.
                "progress_done": state.progress_done,
                "progress_total": state.progress_total,
                "progress_label": state.progress_label,
                # For the always-visible run bar: whether it is paused, and a
                # single percentage computed here so the bar and the run screen
                # can never disagree about how far along the run is.
                "paused": bool(state.paused),
                "percent": _run_percent(
                    state.completed_rounds or state.round,
                    state.total_rounds,
                    state.progress_done,
                    state.progress_total,
                    status,
                ),
            }
        }
    latest = runs.latest()
    if latest:
        return {"run": latest}
    return {"run": None}


def _is_local_url(url: str) -> bool:
    """True when the teacher runs on this PC."""
    lowered = (url or "").lower()
    return any(host in lowered for host in ("127.0.0.1", "localhost", "0.0.0.0"))


@app.post("/api/estimate")
def estimate(body: RunRequest) -> dict:
    """
    Pre-flight cost for every teacher call this run will make.

    Includes the quiz, outline, question writing, and every grading call, because
    those all spend real money. A non-local teacher with no known price is
    reported as unknown, never as free.
    """
    from distillstudio.budget import SpendLedger, is_priced

    pairs = max(10, int(body.pairs))
    graded_per_score = max(2, pairs // 2)
    # Quiz, outline, question writing, then a score before and after training.
    calls = 2 + (pairs // 6 + 1) + graded_per_score * 2
    if body.preferences:
        calls += graded_per_score

    if _is_local_url(body.teacher_url):
        return {
            "ok": True,
            "calls": calls,
            "usd": 0.0,
            "pairs": pairs,
            "free": True,
            "known_price": True,
        }

    name = (body.teacher_model or "").strip()
    if not is_priced(name):
        return {
            "ok": False,
            "needs_price": True,
            "model": name or "(no model name)",
            "calls": calls,
            "pairs": pairs,
            "message": (
                f"I don't know the price of {name or 'that model'}. Enter the price per "
                "1M tokens (prompt and answer) so the cap can actually protect you."
            ),
        }

    ledger = SpendLedger(cap_usd=1e9, model_name=name)
    usd = ledger.preflight(calls, prompt_tokens=900, completion_tokens=800)
    return {
        "ok": True,
        "calls": calls,
        "usd": round(usd, 4),
        "pairs": pairs,
        "free": usd <= 0,
        "known_price": True,
    }


@app.post("/api/runs/stop")
def stop_run() -> dict:
    """Stop the running job. The round in progress finishes, then it halts."""
    job = _JOB
    if job is None or not job.running:
        return {"ok": False, "message": "Nothing is running."}
    job.stop()
    return {"ok": True, "message": "Stopping after the current step."}


@app.post("/api/runs/pause")
def pause_run() -> dict:
    """Hold the run where it is. It keeps its place and resumes from there."""
    job = _JOB
    if job is None or not job.running:
        return {"ok": False, "message": "Nothing is running."}
    job.pause()
    return {"ok": True, "message": "Paused. It will hold after the step in progress."}


@app.post("/api/runs/resume")
def resume_run() -> dict:
    """Continue a paused run from exactly where it stopped."""
    job = _JOB
    if job is None or not job.running:
        return {"ok": False, "message": "Nothing is running."}
    job.resume()
    return {"ok": True, "message": "Running again."}


@app.get("/api/runs")
def run_history() -> dict:
    from distillstudio import runs

    return {"runs": runs.listing()}


@app.get("/api/runs/{run_id}")
def run_detail(run_id: str) -> dict:
    from distillstudio import runs

    record = runs.load(run_id)
    if not record:
        return {"ok": False, "message": "No run with that id."}
    return {"ok": True, "run": record}


@app.post("/api/runs/{run_id}/spotcheck")
def save_spotcheck(run_id: str, body: dict) -> dict:
    """Store Marcus's agree/disagree votes on a run, so the check is not lost."""
    from distillstudio import runs

    record = runs.load(run_id)
    if not record:
        return {"ok": False, "message": "No run with that id."}
    agree = int(body.get("agree", 0) or 0)
    disagree = int(body.get("disagree", 0) or 0)
    record["spotcheck"] = {"agree": agree, "disagree": disagree}
    runs.save(record)
    return {"ok": True}


@app.get("/api/events")
def events(request: Request) -> StreamingResponse:
    """
    Live telemetry for the run screen.

    This used to be a plain generator looping `while True` with `time.sleep(1)`.
    Starlette runs a sync generator one `next()` at a time in the AnyIO thread
    pool, and `time.sleep` holds that pooled thread. The generator never returned,
    so every abandoned tab, reload, or closed window permanently parked one thread
    until the pool was full. Measured: at 40 parked streams (the pool size) the
    whole app stopped answering and even `/` took 8.6 s instead of 15 ms. That is
    the hang where the GUI sits and nothing responds.

    So it is async now. No thread is held while waiting, and the loop exits as soon
    as the browser disconnects, so streams cannot accumulate.
    """
    from distillstudio.gpu import vram_split

    async def stream():
        import asyncio

        def read_now() -> str:
            # Everything here blocks: NVML sampling, runs.latest() reading files,
            # and vram_split() shelling out to "lms ps" (~240 ms). Running it in
            # the threadpool keeps the event loop free, and because the call
            # finishes and returns, the thread is released each time. That is the
            # difference from the old bug, where a thread stayed parked forever.
            _sync_teacher_kind()
            sample = GPU.sample()
            payload = {
                "gpu": {
                    "load": round(sample.util_pct, 0),
                    "vram_used": round(sample.vram_used_gb, 2),
                    "vram_total": round(sample.vram_total_gb, 2),
                    "temp": round(sample.temp_c, 0),
                }
            }
            payload["run"] = current_run().get("run")
            payload["split"] = vram_split().as_dict()
            return f"data: {json.dumps(payload)}\n\n"

        try:
            while True:
                # Stop as soon as the client is gone. Without this the generator
                # is only closed when garbage collection gets to it, which is far
                # too late to matter.
                if await request.is_disconnected():
                    return
                yield await run_in_threadpool(read_now)
                # asyncio.sleep, not time.sleep: this must not block a thread.
                await asyncio.sleep(1)
        except asyncio.CancelledError:
            # The client vanished mid-yield. Normal, not an error.
            return

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.get("/api/adapters")
def adapters() -> dict:
    from distillstudio import model

    items = []
    for row in model.list_adapters():
        items.append(
            {
                "name": row.get("name", ""),
                "path": row.get("path", ""),
                "base": row.get("base_repo", ""),
                "score": row.get("final_loss"),
                "is_tiny": bool(row.get("is_tiny")),
            }
        )
    return {"adapters": items}


@app.get("/api/disk")
def disk_usage() -> dict:
    """
    Where the space went, and what is safe to remove.

    Every export keeps a full merged copy of the base model next to the GGUF.
    That is the single biggest user of disk, and it is not needed once the GGUF
    exists. This reports it separately so the screen can offer to clean it.
    """
    import shutil

    from distillstudio.config import DATA_DIR

    def size_gb(path) -> float:
        if not path.exists():
            return 0.0
        total = 0
        for item in path.rglob("*"):
            if item.is_file():
                try:
                    total += item.stat().st_size
                except OSError:
                    pass
        return round(total / (1024**3), 2)

    exports = DATA_DIR / "exports"
    merged = exports  # count merged folders specifically below
    merged_gb = 0.0
    if exports.exists():
        for folder in exports.rglob("merged"):
            if folder.is_dir():
                merged_gb += size_gb(folder)

    free, total = 0.0, 0.0
    try:
        usage = shutil.disk_usage(str(DATA_DIR))
        free = round(usage.free / (1024**3), 1)
        total = round(usage.total / (1024**3), 1)
    except Exception:
        pass

    return {
        "data_gb": size_gb(DATA_DIR),
        "adapters_gb": size_gb(DATA_DIR / "adapters"),
        "exports_gb": size_gb(exports),
        "library_gb": size_gb(DATA_DIR / "library"),
        "merged_gb": round(merged_gb, 2),
        "free_gb": free,
        "disk_gb": total,
    }


@app.post("/api/disk/cleanup")
def disk_cleanup() -> dict:
    """
    Delete only the merged working copies inside data/exports.

    A merged copy is an intermediate file: the GGUF next to it already holds
    the model. Adapters, questions, books, and exported GGUFs are never touched.
    """
    import shutil

    from distillstudio.config import DATA_DIR

    exports = DATA_DIR / "exports"
    removed = 0
    freed = 0.0
    if exports.exists():
        for folder in list(exports.rglob("merged")):
            if not folder.is_dir():
                continue
            try:
                freed += sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
            except OSError:
                pass
            shutil.rmtree(folder, ignore_errors=True)
            removed += 1
    return {
        "ok": True,
        "removed": removed,
        "freed_gb": round(freed / (1024**3), 2),
        "message": f"Removed {removed} merged working copies, freeing {round(freed / (1024**3), 2)} GB. "
        "Your exported models and saved adapters were left alone.",
    }


class ExportRequest(BaseModel):
    adapter_path: str
    quant: str = "Q4_K_M"


@app.post("/api/export")
def export_model(body: ExportRequest) -> dict:
    from distillstudio import models_io

    result = models_io.export_adapter(body.adapter_path, quant=body.quant)
    return {
        "ok": result.ok,
        "message": result.message,
        "gguf": result.gguf_path,
        "steps": result.steps,
    }


@app.get("/api/export/tools")
def export_tools() -> dict:
    from distillstudio import models_io

    return models_io.tools_status()


class StaticNoCache(StaticFiles):
    """Serve the UI files without caching, so an update is never masked."""

    def is_not_modified(self, response_headers, request_headers) -> bool:  # noqa: ANN001
        return False

    async def get_response(self, path, scope):  # noqa: ANN001
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-store"
        return response


app.mount("/static", StaticNoCache(directory=WEB), name="static")
