"""
Distillation rounds: teacher generates -> student trains -> score -> keep or roll back.

The loop is deliberately conservative. A round is only kept if the new adapter
scores strictly better than the best adapter so far, so the model can only move
forward. Everything is written to disk as it happens, which is what makes an
unattended overnight run resumable after a crash or restart.

VRAM note: the teacher (LM Studio) and the student cannot both be resident on a
16 GB card. The teacher is used to build data first; training then happens with
the teacher idle. Do not run both at once.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from . import data_gen, evaluate, model, runs
from .config import DATA_DIR, load_settings as load_config_settings
from .gpu import (
    clear_student_vram,
    clear_teacher_vram,
    current_process_gb,
    record_student_vram,
    record_teacher_vram,
    vram_split,
)

DISTILL_DIR = DATA_DIR / "distill"
DISTILL_DIR.mkdir(parents=True, exist_ok=True)
PROGRESS_PATH = DISTILL_DIR / "progress.json"

# Rough public list prices in USD per 1M tokens, used only for the estimate.
PRICE_TABLE = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "claude-3-5-haiku": (0.80, 4.00),
    "local": (0.0, 0.0),
}


@dataclass
class RoundConfig:
    topic: str = ""
    rounds: int = 3
    pairs_target: int = 400
    # How many Q&A pairs to request from one book chunk. This is not
    # rounds_per_chunk: that old field was 1 and was being passed through by
    # mistake, so each chunk only produced one pair instead of four.
    pairs_per_chunk: int = 4
    use_reference: bool = False
    use_preferences: bool = False
    # When False, the run pauses after the quiz is written so it can be reviewed.
    skip_review: bool = False
    # A saved model to continue from ("My Models"), so earlier topics are kept.
    parent_model: str = ""
    base_model: str = "Qwen2.5-3B-Instruct"
    # When set, trains this Hugging Face repo instead of a built-in picker choice.
    base_repo: str = ""
    base_params_b: float | None = None
    learning_rate: float = 2e-5
    epochs: float = 1.0
    spend_cap_usd: float = 2.0
    eval_items: int = 40


@dataclass
class DistillState:
    running: bool = False
    round: int = 0
    total_rounds: int = 0
    phase: str = "Idle."
    best_score: float = 0.0
    last_score: float = 0.0
    kept_rounds: int = 0
    spent_usd: float = 0.0
    pairs_made: int = 0
    topic: str = ""
    run_id: str = ""
    completed_rounds: int = 0
    best_adapter: str = ""
    general_score: float = 0.0
    complete: bool = False
    message: str = "Idle."
    # Every distinct message this run has been in, for the progress timeline.
    stages: list[str] = field(default_factory=list)
    # Everything the grader saw for the last scored model.
    graded: list[dict] = field(default_factory=list)
    # The first round's starting score, so the headline never moves per round.
    started_at: float = 0.0
    start_score: float = 0.0
    start_general: float = 0.0
    # "verified" or "overall": which kind of score the headline is quoting.
    headline_basis: str = "overall"
    verified_score: float = 0.0
    verified_n: int = 0
    unverified_score: float = 0.0
    unverified_n: int = 0
    best_topic_score: float = 0.0
    # The My Models entry this run produced or extended.
    model_name: str = ""
    # True when the run has written the quiz and is waiting for a human to look.
    awaiting_review: bool = False
    history: list[dict] = field(default_factory=list)
    stopped_reason: str = ""
    before_vs_after: list[dict] = field(default_factory=list)
    # Fine-grained progress inside a long step ("grading answer 42 of 204").
    # Without this the screen sat on one line for minutes with no way to tell
    # work from a hang.
    progress_done: int = 0
    progress_total: int = 0
    progress_label: str = ""
    # True while the user has paused the run. The worker is parked between units
    # of work, not killed, so resuming continues from the same place.
    paused: bool = False


def plan_run(saved: dict | None, topic: str, resume: bool) -> dict:
    """
    Decide what a Start button is allowed to carry forward.

    A new run starts at round 1 with zero spend. Resume continues an unfinished
    run of the same topic, and only that run's spend and round number.
    """
    topic = (topic or "").strip()
    saved = saved or {}
    same_unfinished = (
        resume
        and (saved.get("topic") or "") == topic
        and not saved.get("complete", True)
        and bool(saved.get("run_id"))
    )
    if same_unfinished:
        return {
            "run_id": str(saved.get("run_id")),
            "completed_rounds": int(saved.get("completed_rounds") or 0),
            "spent_usd": float(saved.get("spent_usd") or 0.0),
            "history": list(saved.get("history") or []),
            "best_score": float(saved.get("best_score") or 0.0),
            "best_adapter": str(saved.get("best_adapter") or ""),
            "kept_rounds": int(saved.get("kept_rounds") or 0),
            "resumed": True,
        }
    return {
        "run_id": uuid.uuid4().hex[:12],
        "completed_rounds": 0,
        "spent_usd": 0.0,
        "history": [],
        "best_score": 0.0,
        "best_adapter": "",
        "kept_rounds": 0,
        "resumed": False,
    }


def _teacher_is_local(teacher, price_model: str = "") -> bool:
    """
    True when this run's teacher runs on this PC.

    Decided by the address, not the model name: testing the name made every
    local run look remote, so the teacher was never unloaded before training and
    the two competed for the card. A price of "local" is the other signal.
    """
    url = str(getattr(teacher, "base_url", "") or "").lower()
    return any(host in url for host in ("127.0.0.1", "localhost", "0.0.0.0")) or price_model == "local"


def _teacher_usage_gb(teacher) -> float:
    """
    How much the local teacher is holding, from LM Studio itself.

    LM Studio reports the size of the loaded model; the whole card figure minus
    this app's own share is the honest upper bound, so take the smaller.
    """
    try:
        from . import models_io

        loaded = models_io.teacher_resident_gb(getattr(teacher, "model", ""))
        if loaded > 0:
            return loaded
    except Exception:
        pass
    used, _total = 0.0, 0.0
    try:
        from .gpu import _device_used_gb

        used, _total = _device_used_gb()
    except Exception:
        return 0.0
    return max(0.0, used - current_process_gb())


def student_spec(cfg: "RoundConfig") -> model.ModelSpec:
    """One place that decides which student to train, honours base_repo."""
    if (cfg.base_repo or "").strip():
        return model.spec_from_repo(cfg.base_repo.strip(), cfg.base_params_b)
    return model.resolve_spec(cfg.base_model)


def should_keep(before: float, after: float, margin: float = 0.01) -> bool:
    """
    A round is kept only if it beat the model it started from.

    This used to compare against the all-time best, which starts at 0 on a fresh
    run, so a round that made the model worse was still called "kept".
    """
    return float(after) > float(before) + margin


class DistillJob:
    def __init__(self) -> None:
        self.state = DistillState()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        # Pause is cooperative: long loops call _wait_if_paused() between units of
        # work, so a pause takes effect after the answer or question in flight
        # rather than killing a half-finished teacher call.
        self._pause = threading.Event()
        self._lock = threading.Lock()
        self._consecutive = 0
        self._ledger = None
        self._record: dict = {}
        self._start_adapter = ""
        # The last meaningful progress line, so Resume can restore it even when
        # `phase` has not been set for the current stage.
        self._last_live_message = ""

    @property
    def running(self) -> bool:
        return self.state.running

    @property
    def paused(self) -> bool:
        return self._pause.is_set()

    def pause(self) -> None:
        """Ask the run to hold where it is. It resumes from the same place."""
        self._pause.set()
        self.state.paused = True
        self.state.message = "Paused. Press Resume to carry on."

    def resume(self) -> None:
        """Let a paused run continue from exactly where it stopped."""
        now = self.state
        # Work out the line before clearing the flag, so _set_progress and the
        # paused guards cannot race with it.
        if now.progress_total and now.progress_label:
            restored = f"{now.phase} · {now.progress_done} of {now.progress_total} {now.progress_label}"
        else:
            # phase is only set once per stage, and is still "Idle." during quiz
            # writing, so fall back to the last real message rather than showing
            # a stale "Idle." on a run that is about to carry on.
            restored = now.phase if now.phase and now.phase != "Idle." else (
                self._last_live_message or "Working..."
            )
        self._pause.clear()
        now.paused = False
        now.message = restored

    def _wait_if_paused(self) -> None:
        """
        Block the worker while paused, without spinning.

        Called between expensive units of work (an answered question, a graded
        answer, a written batch). Waiting on the stop flag with a timeout means a
        Stop still works immediately while the run is paused, instead of leaving
        the worker asleep with no way out.
        """
        if not self._pause.is_set():
            return
        while self._pause.is_set() and not self._stop.is_set():
            self._stop.wait(0.25)

    @property
    def stop_requested(self) -> bool:
        """
        Whether the user asked this run to stop.

        Public so the server can describe a finished run correctly: a clean stop
        leaves stopped_reason empty, so asking the flag is the only way to tell a
        stopped run from one that finished every round.
        """
        return self._stop.is_set()

    def stop(self) -> None:
        self._stop.set()
        # A stopped run must not stay parked in the pause loop.
        self._pause.clear()
        self.state.paused = False
        self.state.message = "Stopping after this round..."

    def estimated_cost(self, pairs: int, model_name: str) -> float:
        """Very rough: assumes ~450 prompt and ~180 completion tokens per pair."""
        key = next((k for k in PRICE_TABLE if k in (model_name or "").lower()), "local")
        pin, pout = PRICE_TABLE[key]
        prompt_tokens = pairs * 450 / 1e6
        out_tokens = pairs * 180 / 1e6
        return prompt_tokens * pin + out_tokens * pout

    def resume_state(self) -> dict:
        if not PROGRESS_PATH.exists():
            return {}
        try:
            return json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save(self) -> None:
        payload = {
            "round": self.state.round,
            "completed_rounds": self.state.completed_rounds,
            "best_score": self.state.best_score,
            "best_adapter": self.state.best_adapter,
            "spent_usd": self.state.spent_usd,
            "pairs_made": self.state.pairs_made,
            "topic": self.state.topic,
            "run_id": self.state.run_id,
            "kept_rounds": self.state.kept_rounds,
            "general_score": self.state.general_score,
            "complete": self.state.complete,
            "history": self.state.history,
            "stages": self.state.stages,
            # Live GPU split, so the screen never has to guess.
            "vram": vram_split().as_dict(),
            "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        PROGRESS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self._save_record()

    def _save_record(self) -> None:
        """
        Keep the durable run record up to date.

        Written on every stage change so a crash, a restart, or closing the
        browser still leaves a morning result behind.
        """
        record = getattr(self, "_record", None)
        if not record:
            return
        st = self.state
        # Keep the last real progress line for Resume to restore. Pause notices
        # and idle placeholders are not progress, so they are skipped.
        if st.message and not st.paused and st.message != "Idle.":
            self._last_live_message = st.message
        last = st.history[-1] if st.history else {}
        # Remember each distinct stage once, so a reopened page can show the
        # whole timeline instead of only the current line. Progress counters are
        # skipped: "42 of 204 graded" is a live number, not a stage, and would
        # otherwise fill the whole list with one line per answer.
        if (
            st.message
            and not st.progress_total
            and not st.paused
            and (not st.stages or st.stages[-1] != st.message)
        ):
            if len(st.stages) < 40:
                st.stages.append(st.message)
        record.update(
            {
                "status": (
                    "review" if st.awaiting_review
                    else "running" if st.running
                    # A run the user stopped is not "done": it did not finish its
                    # rounds. Asking the stop flag directly is the only reliable
                    # signal, because stopped_reason is reserved for failures and
                    # is empty for a clean stop, so these runs were filed as done.
                    else "stopped" if self._stop.is_set() or st.stopped_reason
                    else "done"
                ),
                "round": st.round,
                "rounds": st.total_rounds,
                "phase": st.phase,
                "message": st.message,
                "pairs": st.pairs_made,
                "spent_usd": round(st.spent_usd, 4),
                "general": st.general_score,
                "verified_score": round(st.verified_score, 2),
                "verified_n": st.verified_n,
                "unverified_score": round(st.unverified_score, 2),
                "unverified_n": st.unverified_n,
                # The headline is the run's own story: where it started, and the
                # best score it actually kept. A discarded last round must not
                # become the "after" number.
                "before": round(st.start_score, 2) if st.start_score else None,
                "after": round(st.best_score, 2) if st.best_score else None,
                "headline_basis": st.headline_basis,
                "kept": st.kept_rounds > 0,
                "no_gain": bool(st.complete and st.kept_rounds == 0 and st.history),
                "kept_rounds": st.kept_rounds,
                "adapter": st.best_adapter,
                "history": st.history,
                "answers": st.before_vs_after[:6],
                "graded": st.graded[:60],
                "unscored": sum(1 for row in st.graded if row.get("unscored")),
                "stages": st.stages,
                "error": st.stopped_reason[:600],
                "minutes": round((time.time() - record.get("_t0", time.time())) / 60, 1),
            }
        )
        try:
            runs.save(record)
        except Exception:
            # A broken history file must never stop an overnight run.
            pass

    # -- main loop --------------------------------------------------------
    def start(
        self,
        cfg: RoundConfig,
        teacher: data_gen.Teacher | None,
        chunks: list[dict],
        teacher_price_model: str = "",
        resume: bool = False,
    ) -> None:
        if self.state.running:
            raise RuntimeError("A distillation run is already running.")
        topic = (cfg.topic or "").strip()
        planned = plan_run(self.resume_state(), topic, resume)
        self.state = DistillState(
            running=True,
            total_rounds=int(cfg.rounds),
            topic=topic,
            run_id=planned["run_id"],
            completed_rounds=planned["completed_rounds"],
            spent_usd=planned["spent_usd"],
            history=planned["history"],
            best_score=planned["best_score"],
            best_adapter=planned["best_adapter"],
            kept_rounds=planned["kept_rounds"],
            message="Continuing the unfinished run..." if planned["resumed"] else "Preparing...",
        )
        if not self.state.best_adapter and getattr(self, "_start_adapter", ""):
            # Begin from the saved model's adapter, so the earlier topics stay
            # learned and this run builds on them rather than starting over.
            self.state.best_adapter = self._start_adapter
        self._stop.clear()
        # Starting from a saved model: its adapter is the starting point, and
        # some of its older questions are mixed into training so it does not
        # forget them.
        start_adapter = ""
        if (cfg.parent_model or "").strip():
            from . import my_models

            parent_card = my_models.load(cfg.parent_model.strip())
            if parent_card is not None and parent_card.adapter_path.exists():
                start_adapter = str(parent_card.adapter_path)
        self._start_adapter = start_adapter
        if start_adapter:
            self.state.best_adapter = start_adapter
        self._record = {
            "id": runs.new_id(),
            "topic": topic,
            "student": cfg.base_repo or cfg.base_model,
            "student_label": cfg.base_model,
            "teacher": getattr(teacher, "model", "") or ("none" if teacher is None else ""),
            # Whether that teacher runs on this PC. Stored with the run so the
            # video-memory panel can still label things correctly after a page
            # reload or a server restart, not only while a run is live.
            "teacher_url": getattr(teacher, "base_url", "") or "",
            "teacher_is_local": _teacher_is_local(teacher, teacher_price_model),
            "pairs_target": int(cfg.pairs_target),
            "rounds": int(cfg.rounds),
            "cap_usd": float(cfg.spend_cap_usd or 0),
            "preferences": bool(cfg.use_preferences),
            "status": "running",
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "_t0": time.time(),
            "before": None,
            "after": None,
            "general": 0.0,
            "kept": False,
            "spent_usd": 0.0,
            "history": [],
            "answers": [],
        }
        self._save_record()
        self._thread = threading.Thread(
            target=self._run,
            args=(cfg, teacher, chunks, teacher_price_model),
            daemon=True,
        )
        self._thread.start()

    def _fail(self, msg: str) -> None:
        self.state.running = False
        self.state.stopped_reason = msg
        self.state.message = msg

    def _run(self, cfg, teacher, chunks, price_model) -> None:
        st = self.state
        # "Local" means the teacher runs on this PC, which is decided by the
        # address, not the model name (see _teacher_is_local).
        local_teacher = _teacher_is_local(teacher, price_model)
        # Tell the video-memory panel which kind of teacher this run has, so a
        # model left open in LM Studio is not labelled as this run's teacher when
        # the run is actually talking to a cloud API.
        from . import gpu as _gpu

        _gpu.set_teacher_kind(local_teacher)
        try:
            from .budget import SpendLedger

            # The ledger must exist before the quiz is written, otherwise the
            # quiz and every grading call would spend money outside the cap.
            ledger = SpendLedger(
                float(cfg.spend_cap_usd or 0),
                (price_model or getattr(teacher, "model", "") or "local"),
            )
            ledger.spent = float(st.spent_usd)
            self._ledger = ledger
            if ledger.unpriced:
                self._fail(
                    f"I don't know the price of {price_model or 'this teacher'}, so I stopped "
                    "before spending anything. Add its price per 1M tokens in Settings."
                )
                return

            # The quiz is written by the teacher, so a local teacher must be
            # resident before anything asks it for questions. Without this the
            # very first call fails and a UI-started run dies immediately.
            if teacher is not None and (cfg.topic or "").strip() and local_teacher:
                from . import models_io

                st.message = "Loading the teacher..."
                ok, detail = models_io.load_local_teacher(getattr(teacher, "model", ""))
                if not ok:
                    self._fail(
                        "The teacher could not be loaded, so no quiz or questions could be "
                        f"written. {detail[:200]}"
                    )
                    return

            if (cfg.topic or "").strip() and teacher is not None:
                st.message = "Writing the held-out quiz..."
                if local_teacher:
                    # Recorded before the call as well as after, because this is
                    # the whole time the teacher is resident on the card.
                    record_teacher_vram(_teacher_usage_gb(teacher))
                items = evaluate.ensure_topic_test(
                    cfg.topic.strip(),
                    teacher,
                    rounds=int(cfg.rounds),
                    budget=ledger,
                    should_stop=self._stop.is_set,
                    should_pause=self._wait_if_paused,
                )
                if local_teacher:
                    record_teacher_vram(_teacher_usage_gb(teacher))
                # Ground every key in a real source when the quiz is new. This
                # runs once; the quiz is reused after that, so scores stay
                # comparable and lookups are never repeated at grading time.
                settings_now = load_config_settings()
                if (settings_now.get("fact_sources") or {}).get("mode", "wikipedia") != "off":
                    # "Not grounded yet" means no source was ever attached and no
                    # flag was set. Label alone is not enough: it defaults to
                    # "unverified", so testing it skipped grounding entirely.
                    unreviewed = [
                        i for i in items
                        if i.group == "topic" and not i.source_url and not i.flag and i.label != "computed"
                    ]
                    if unreviewed:
                        st.message = "Checking the quiz against your sources..."
                        items = evaluate.ground_quiz(
                            items,
                            teacher,
                            settings_now,
                            budget=ledger,
                            log=lambda m: setattr(self.state, "message", m),
                            should_stop=self._stop.is_set,
                            should_pause=self._wait_if_paused,
                        )
                        evaluate.save_topic_test(cfg.topic.strip(), items)
                    # A key check, so a question the teacher contradicts is caught
                    # before any training time is spent on it.
                    ungrounded = [i for i in items if i.group == "topic" and i.label == "source-backed"]
                    if ungrounded and not self._stop.is_set():
                        st.message = "Checking that the teacher agrees with its own keys..."
                        items = evaluate.answer_key_check(
                            items,
                            teacher,
                            budget=ledger,
                            should_stop=self._stop.is_set,
                            should_pause=self._wait_if_paused,
                        )
                        evaluate.save_topic_test(cfg.topic.strip(), items)

                # Stop must be honoured before any round begins. Every long step
                # above now checks the flag, so reaching here means the user asked
                # to stop while the quiz was being written. There is no round to
                # finish, so end the run here rather than continuing into training.
                if self._stop.is_set():
                    st.message = "Stopped by the user."
                    st.complete = True
                    st.running = False
                    self._save()
                    return

            # Stop here so the quiz can be read and edited before any training
            # time is spent. A quiz that has already been labelled by the source
            # pass is treated as reviewed, so pressing Start again trains instead
            # of pausing forever. "Skip review" is the overnight path.
            already_grounded = any(
                i.group == "topic" and i.label in {"source-backed", "computed"}
                for i in items
            )
            if (
                not cfg.skip_review
                and not already_grounded
                and (cfg.topic or "").strip()
                and teacher is not None
                and not st.completed_rounds
            ):
                st.phase = "Waiting for you to check the quiz"
                st.message = (
                    "The quiz is written. Check it on the Review screen, then press Start training."
                )
                st.awaiting_review = True
                st.running = False
                self._save()
                return
            if cfg.eval_items and len(items) > cfg.eval_items:
                # Keep the general-ability questions even when the topic quiz is trimmed.
                general = [item for item in items if item.group == "general"]
                topic_items = [item for item in items if item.group != "general"]
                items = topic_items[: max(0, cfg.eval_items - len(general))] + general

            st.spent_usd = ledger.spent

            for r in range(int(st.completed_rounds), int(cfg.rounds)):
                if self._stop.is_set():
                    st.message = "Stopped by the user."
                    break

                st.round = r + 1
                st.phase = f"Round {st.round}: generating data"
                st.message = st.phase
                self._save()

                # ---- 1. teacher writes more Q&A -------------------------
                if teacher is not None and (cfg.topic or "").strip():
                    topic = cfg.topic.strip()
                    have = len(data_gen.load_topic_pairs(topic))
                    st.pairs_made = have
                    st.topic = topic
                    if have >= int(cfg.pairs_target) and have > 0:
                        # Questions from an earlier run are reused on purpose: that
                        # is what makes a resumed run cheap. Say so rather than
                        # silently reporting a different total than was asked for.
                        st.message = (
                            f"Round {st.round}: reusing {have} questions already written "
                            f"for {topic}."
                        )
                    if have < int(cfg.pairs_target) and not ledger.stopped:
                        # The teacher must be resident while it writes (§8.10).
                        if local_teacher:
                            from . import models_io

                            ok, detail = models_io.load_local_teacher(getattr(teacher, "model", ""))
                            st.phase = f"Round {st.round}: teacher loaded" if ok else st.phase
                            if not ok:
                                self._fail(
                                    "The local teacher could not be loaded, so no questions "
                                    f"could be written. {detail[:200]}"
                                )
                                return
                        ref = list(chunks) if cfg.use_reference and chunks else None
                        job = data_gen.TopicJob()
                        job.start(
                            teacher,
                            topic,
                            target_pairs=int(cfg.pairs_target),
                            reference_chunks=ref,
                            budget=ledger,
                        )
                        while job.running:
                            if self._stop.is_set():
                                job.stop()
                            st.phase = f"Round {st.round}: {job.state.message}"
                            st.message = st.phase
                            time.sleep(2)
                        st.pairs_made = len(data_gen.load_topic_pairs(topic))
                        st.spent_usd = ledger.spent
                        self._save()
                        if job.state.failed:
                            self._fail(job.state.message or "The teacher could not write questions.")
                            return
                        if st.pairs_made == 0:
                            self._fail(f"The teacher produced no usable questions for {topic}.")
                            return

                        if cfg.spend_cap_usd and st.spent_usd > float(cfg.spend_cap_usd):
                            self._fail(
                                f"Stopped: estimated spend ${st.spent_usd:.2f} reached the "
                                f"${cfg.spend_cap_usd:.2f} cap."
                            )
                            return
                elif teacher is not None:
                    need = max(0, int(cfg.pairs_target) - st.pairs_made)
                    if need > 0 and chunks:
                        per_chunk = max(1, int(cfg.pairs_per_chunk))
                        want_chunks = max(1, min(len(chunks), need // per_chunk + 1))
                        todo = chunks[:want_chunks]
                        job = data_gen.QAJob()
                        job.start(todo, teacher, pairs_per_chunk=per_chunk, max_chunks=want_chunks)
                        while job.running:
                            if self._stop.is_set():
                                job.stop()
                            st.phase = f"Round {st.round}: {job.state.message}"
                            st.message = st.phase
                            time.sleep(2)
                        produced = int(job.state.pairs)
                        st.pairs_made = len(data_gen.load_all_pairs())
                        st.spent_usd += self.estimated_cost(
                            produced, price_model or teacher.model
                        )
                        self._save()

                        if cfg.spend_cap_usd and st.spent_usd > float(cfg.spend_cap_usd):
                            self._fail(
                                f"Stopped: estimated spend ${st.spent_usd:.2f} reached the "
                                f"${cfg.spend_cap_usd:.2f} cap."
                            )
                            return

                # ---- 2. score the current model ------------------------
                st.phase = f"Round {st.round}: scoring current model"
                st.message = st.phase
                before = self._score(cfg, items=items, teacher=teacher, adapter=st.best_adapter)
                st.last_score = before.topic_score
                st.general_score = before.general_score
                if st.start_score == 0.0:
                    # The run's starting point, in the same currency the round
                    # will be judged in: verified when there is enough of it.
                    st.start_score = (
                        before.verified_score if before.verified_n >= 10 else before.topic_score
                    )
                    st.start_general = before.general_score
                    st.headline_basis = "verified" if before.verified_n >= 10 else "overall"
                self._save()

                # ---- 3. train --------------------------------------
                # Training needs the whole card, so a local teacher is unloaded
                # first and reloaded afterwards for grading (§8.10).
                if teacher is not None and local_teacher:
                    from . import models_io

                    st.message = f"Round {st.round}: freeing GPU memory for training"
                    ok, _detail = models_io.free_teacher_gpu(getattr(teacher, "base_url", ""))
                    clear_teacher_vram()
                    model._clear_vram()
                st.phase = f"Round {st.round}: training"
                st.message = st.phase
                adapter = self._train(cfg, chunks, resume_adapter=st.best_adapter)
                if adapter is None:
                    self._fail("Training did not produce an adapter.")
                    return

                # ---- 4. score the new adapter --------------------------
                st.phase = f"Round {st.round}: scoring new model"
                st.message = st.phase
                if teacher is not None and local_teacher:
                    from . import models_io

                    ok, detail = models_io.load_local_teacher(getattr(teacher, "model", ""))
                    if not ok:
                        self._fail(
                            "Training finished, but the local teacher could not be reloaded "
                            f"to grade the new model. {detail[:200]}"
                        )
                        return
                after_report = self._score(
                    cfg, items=items, teacher=teacher, adapter=adapter
                )
                after = after_report.topic_score
                st.general_score = after_report.general_score
                # With enough verified questions, judge the round on those only.
                # The teacher's own opinion should not decide a keep when the
                # facts can.
                primary_after = (
                    after_report.verified_score
                    if after_report.verified_n >= 10
                    else after_report.topic_score
                )
                primary_before = (
                    before.verified_score if before.verified_n >= 10 else before.topic_score
                )
                st.verified_score = after_report.verified_score
                st.verified_n = after_report.verified_n
                st.unverified_score = after_report.unverified_score
                st.unverified_n = after_report.unverified_n
                # Keep every graded answer, not just three samples, so the results
                # screen can show what was checked and Marcus can spot-check it.
                self.state.graded = after_report.detail
                if after_report.unscored:
                    st.message = (
                        f"Round {st.round}: {after_report.unscored} answer(s) could not be "
                        "graded and were left out of the score."
                    )

                kept = should_keep(primary_before, primary_after)
                general_drop = before.general_score - after_report.general_score
                general_ok = general_drop <= evaluate.MAX_GENERAL_DROP
                kept = kept and general_ok
                entry = {
                    "round": st.round,
                    "score": round(after, 2),
                    "before": round(before.topic_score, 2),
                    "primary_after": round(primary_after, 2),
                    "primary_before": round(primary_before, 2),
                    "verified_score": round(after_report.verified_score, 2),
                    "verified_n": after_report.verified_n,
                    "best": round(max(st.best_score, primary_after if kept else st.best_score), 2),
                    "adapter": adapter,
                    "kept": kept,
                    "spent_usd": round(st.spent_usd, 3),
                    "pairs": st.pairs_made,
                    "general_score": round(st.general_score, 2),
                    "before_general": round(before.general_score, 2),
                    "unscored": after_report.unscored,
                    "when": time.strftime("%H:%M:%S"),
                }
                st.history.append(entry)
                evaluate.append_history(entry)

                st.completed_rounds = st.round
                if kept:
                    # Compare against the model this round actually started from.
                    # The old check compared with 0 on a fresh run, so a round that
                    # made the model worse was still "kept".
                    st.best_score = primary_after
                    st.best_adapter = adapter
                    st.best_topic_score = after
                    st.kept_rounds += 1
                    st.message = (
                        f"Round {st.round} kept: {primary_before:.1f} -> {primary_after:.1f}"
                    )
                    self._save_model_card(cfg, adapter, before, after, after_report)
                elif not general_ok:
                    st.message = (
                        f"Round {st.round} discarded: the topic score rose to {after:.1f}, "
                        f"but general ability fell {general_drop:.0f} points "
                        f"({before.general_score:.0f} to {after_report.general_score:.0f}), "
                        "so it was not kept."
                    )
                else:
                    # Rolling back means not using this adapter for future rounds.
                    # The files stay on disk so nothing is lost, and the next round
                    # starts from the last adapter that actually scored best.
                    st.message = (
                        f"Round {st.round} discarded: {after:.1f} did not beat "
                        f"{before.topic_score:.1f}. Reverted to the previous best."
                    )
                # Side-by-side answers need the card back from the teacher.
                if teacher is not None and local_teacher:
                    from . import models_io

                    models_io.free_teacher_gpu(getattr(teacher, "base_url", ""))
                    model._clear_vram()
                # Compare against the best model this run has kept, not the round
                # that was just thrown away.
                compare_adapter = st.best_adapter or adapter
                st.before_vs_after = self._compare(items, cfg, compare_adapter)
                if cfg.use_preferences:
                    st.message = f"Round {st.round}: building preference pairs"
                    pref_adapter = self._preferences(cfg, teacher, local_teacher, compare_adapter)
                    if pref_adapter:
                        st.message = f"Round {st.round}: scoring the preference model"
                        pref_report = self._score(
                            cfg,
                            items=items,
                            teacher=teacher,
                            adapter=pref_adapter,
                        )
                        if should_keep(max(after, before.topic_score), pref_report.topic_score):
                            st.best_score = pref_report.topic_score
                            st.best_adapter = pref_adapter
                            st.general_score = pref_report.general_score
                            st.message = (
                                f"Round {st.round}: preference training improved it "
                                f"{after:.1f} -> {pref_report.topic_score:.1f}"
                            )
                        else:
                            st.message = (
                                f"Round {st.round}: preference training did not improve it "
                                f"({pref_report.topic_score:.1f} vs {after:.1f}), so it was discarded"
                            )
                        if local_teacher:
                            from . import models_io

                            models_io.load_local_teacher(getattr(teacher, "model", ""))
                self._save()

            st.phase = "Finished."
            st.complete = True
            if not st.stopped_reason:
                st.message = (
                    f"Done. {st.kept_rounds} kept of {st.total_rounds} rounds. "
                    f"Best score {st.best_score:.1f}."
                )
        except Exception as exc:  # noqa: BLE001
            import traceback

            self._consecutive += 1
            st.message = f"Error: {exc}"
            st.stopped_reason = traceback.format_exc()[-1200:]
        finally:
            st.running = False
            # Mark it stopped *before* saving. This used to run the other way
            # round: _save() wrote status "done", and only then did the record
            # say "stopped", so the file on disk disagreed with the screen and a
            # stopped run looked finished.
            if self._stop.is_set() and not st.complete:
                record = getattr(self, "_record", None)
                if record:
                    record["status"] = "stopped"
                    record["message"] = st.message or "Stopped by the user."
            self._save()

    # -- helpers ----------------------------------------------------------
    def _set_progress(self, done: int, total: int, label: str) -> None:
        """
        Record how far through a long step the run is.

        The message is kept short and put in front of the same phase name, so
        the screen can show "Round 1: scoring the new model · 42 of 204 answers"
        and the number visibly climbs instead of one line sitting still.

        Deliberately no save here. The live event stream reads this state in
        memory once a second, and _save() shells out to LM Studio and rewrites
        files, which is far too much to do once per graded answer.
        """
        st = self.state
        st.progress_done = int(done)
        st.progress_total = int(total)
        st.progress_label = label
        # Do not talk over the pause notice. The counts still update, so the bar
        # keeps its percentage, but the line keeps saying it is paused.
        if not st.paused:
            st.message = f"{st.phase} · {done} of {total} {label}"

    def _clear_progress(self) -> None:
        st = self.state
        st.progress_done = 0
        st.progress_total = 0
        st.progress_label = ""
        if not st.paused:
            st.message = st.phase

    def _score(self, cfg: "RoundConfig", items, teacher=None, adapter: str = "") -> evaluate.ScoreReport:
        """
        Answer with the student, unload it, then let the teacher grade.

        The teacher process and the student cannot share the 16 GB card (§8.10).
        Grading happens only after the student weights are gone.
        """
        spec = student_spec(cfg)
        use_qlora = spec.use_qlora or model.free_vram_gb() < 8.0
        model.CHAT.load(spec, adapter, qlora=use_qlora)
        # Remember how much the student was holding, so the screen can show the
        # student and teacher shares separately instead of one opaque total.
        record_student_vram(current_process_gb())
        replies: list[str] = []
        try:
            total_items = max(1, len(items))
            for answered, item in enumerate(items, start=1):
                # Pause and Stop have to work here. This loop answers every quiz
                # question, which took minutes on a 40-question quiz; ignoring the
                # flags meant pressing either button did nothing until it finished,
                # so the screen looked hung and no new run could start.
                self._wait_if_paused()
                if self._stop.is_set():
                    break
                self._set_progress(answered, total_items, "answers")
                # 512 tokens, not 180: a reasoned answer that gets cut off before
                # it states a required fact would be marked wrong for no reason.
                replies.append(
                    model.CHAT.reply(item.question, [], max_new_tokens=512, deterministic=True)
                )
        finally:
            model.CHAT.unload()
            model._clear_vram()
            clear_student_vram()
        self._clear_progress()
        if teacher is not None and any(item.method == "judge" for item in items):
            ledger = getattr(self, "_ledger", None)
            report = evaluate.score_answers(
                items,
                replies,
                teacher,
                budget=ledger,
                on_progress=lambda done, total: self._set_progress(done, total, "graded"),
                should_stop=self._stop.is_set,
                should_pause=self._wait_if_paused,
            )
            if ledger is not None:
                self.state.spent_usd = ledger.spent
            return report
        # No teacher: exact checks only. Open items fall back to exact overlap.
        return evaluate.score_answers(items, replies, teacher=None)

    def _save_model_card(self, cfg, adapter: str, before, after, report) -> None:
        """
        Save a kept model with its card, and make sure older topics survived.

        When the run continued from an earlier model, that model's older topics
        are scored again. If one fell by more than a few points, the new topic is
        not saved, so a model cannot quietly forget what it already knew.
        """
        from . import my_models

        topic = (cfg.topic or "").strip()
        if not topic:
            return
        spec = student_spec(cfg)
        try:
            if cfg.parent_model:
                parent = my_models.load(cfg.parent_model)
                if parent is None:
                    return
                older = my_models.replay_topics(parent, topic)
                scores: dict[str, float] = {}
                for older_topic in older[:3]:
                    older_items = evaluate.load_topic_test(older_topic)
                    topic_items = [i for i in older_items if i.group == "topic" and i.usable]
                    if not topic_items:
                        continue
                    old_report = self._score(cfg, items=topic_items, teacher=None, adapter=adapter)
                    scores[older_topic] = old_report.topic_score
                problems = my_models.regression_against(parent, scores)
                if problems:
                    self.state.message = (
                        f"Kept for {topic}, but not saved to My Models: "
                        + "; ".join(problems)
                        + "."
                    )
                    return
                child = my_models.clone_for_topic(parent, topic)
                child.adapter_path.mkdir(parents=True, exist_ok=True)
                from pathlib import Path
                import shutil

                shutil.copytree(Path(adapter), child.adapter_path, dirs_exist_ok=True)
                my_models.add_topic(
                    child,
                    topic,
                    before.topic_score,
                    after,
                    report.general_score,
                    self.state.run_id,
                    getattr(self, "_record", {}).get("teacher", ""),
                )
                self.state.model_name = child.name
                return
            card = my_models.save_from_run(
                adapter,
                spec.repo,
                spec.label,
                topic,
                before.topic_score,
                after,
                report.general_score,
                self.state.run_id,
                teacher=getattr(self, "_record", {}).get("teacher", ""),
            )
            if card is not None:
                self.state.model_name = card.name
        except Exception:
            # Saving to My Models must never break the run itself.
            pass

    def _train(self, cfg: RoundConfig, chunks: list[dict], resume_adapter: str = "") -> str | None:
        spec = student_spec(cfg)
        job = model.TrainJob()
        try:
            job.start(
                spec,
                chunks,
                epochs=cfg.epochs,
                lr=cfg.learning_rate,
                sample_every_s=600,
                raw_text_mode=False,
                general_fraction=0.30,
                topic=cfg.topic,
                resume_adapter=resume_adapter,
            )
        except Exception:
            return None

        while job.running:
            if self._stop.is_set():
                job.stop()
            # Training is the student's turn on the card; measure it live.
            record_student_vram(current_process_gb())
            self.state.message = f"{self.state.phase} · {job.state.message}"
            time.sleep(3)
        clear_student_vram()

        return job.state.adapter_path or None

    def _preferences(self, cfg: RoundConfig, teacher, local_teacher: bool, adapter: str) -> str:
        """
        Sample answers, rank them, train DPO. Returns a new adapter path or "".

        The student and the teacher never share the card: sampling happens first,
        then the student is gone before any ranking call (§8.10).
        """
        import json as _json

        from . import preferences

        st = self.state
        topic = (cfg.topic or "").strip()
        if not topic:
            return ""
        questions = [p.question for p in data_gen.load_topic_pairs(topic)][:40]
        if len(questions) < 5:
            st.message = (
                f"Round {st.round}: only {len(questions)} questions are available, so the "
                "preference stage needs at least 5 and was skipped"
            )
            return ""

        spec = student_spec(cfg)
        sample_path = preferences.pref_dir(topic) / "distill_samples.jsonl"
        answers: dict[str, list[str]] = {}
        if sample_path.exists():
            for line in sample_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        row = _json.loads(line)
                        answers[row["question"]] = row["answers"]
                    except Exception:
                        continue

        todo = [q for q in questions if len(answers.get(q, [])) < 2]
        if todo:
            st.phase = f"Round {st.round}: letting the student answer for the preference pairs"
            use_qlora = spec.use_qlora or model.free_vram_gb() < 8.0
            model.CHAT.load(spec, adapter, qlora=use_qlora)
            try:
                with sample_path.open("a", encoding="utf-8") as handle:
                    total = len(todo)
                    for done, question in enumerate(todo, start=1):
                        self._set_progress(done, total, "questions sampled")
                        two = [
                            model.CHAT.reply(question, [], max_new_tokens=90),
                            model.CHAT.reply(question, [], max_new_tokens=90),
                        ]
                        answers[question] = two
                        handle.write(_json.dumps({"question": question, "answers": two}, ensure_ascii=False) + "\n")
                        handle.flush()
            finally:
                model.CHAT.unload()
                model._clear_vram()
            self._clear_progress()

        # Student is unloaded; bring the teacher back to rank.
        if local_teacher:
            from . import models_io

            st.phase = f"Round {st.round}: reloading the teacher to compare answers"
            st.message = st.phase
            ok, _detail = models_io.load_local_teacher(getattr(teacher, "model", ""))
            if not ok:
                st.message = (
                    f"Round {st.round}: the teacher could not be reloaded, so the "
                    "preference stage was skipped"
                )
                return ""

        made = 0
        st.phase = f"Round {st.round}: asking the teacher which answers are better"
        rankable = [q for q in questions if len(answers.get(q, [])) >= 2]
        for done, question in enumerate(rankable, start=1):
            self._set_progress(done, max(1, len(rankable)), "answers compared")
            pair_answers = answers.get(question, [])
            pair = preferences.rank_pair(teacher, question, pair_answers[0], pair_answers[1])
            if pair:
                preferences.append_pair(topic, pair)
                made += 1
        self._clear_progress()
        if made == 0:
            st.message = (
                f"Round {st.round}: the teacher preferred no answer over the other, "
                "so the preference stage was skipped"
            )
            return ""

        if local_teacher:
            from . import models_io

            models_io.free_teacher_gpu(getattr(teacher, "base_url", ""))
            model._clear_vram()

        from . import dpo

        st.phase = f"Round {st.round}: short preference training pass"
        st.message = f"{st.phase} ({made} pairs, a few steps)"
        result = dpo.train_pairs(topic, spec, cfg, log=lambda m: setattr(self.state, "message", m))
        self._clear_progress()
        return result

    def _compare(self, items, cfg: "RoundConfig", adapter: str) -> list[dict]:
        """Side-by-side answers for the first few items, before vs after."""
        spec = student_spec(cfg)
        rows = []
        sample = items[:3]
        try:
            for label, adapter_path in (("before", ""), ("after", adapter)):
                qlora = spec.use_qlora or model.free_vram_gb() < 8.0
                model.CHAT.load(spec, adapter_path, qlora=qlora)
                for it in sample:
                    try:
                        ans = model.CHAT.reply(it.question, [], max_new_tokens=90)
                    except Exception as exc:  # noqa: BLE001
                        ans = f"(error: {exc})"
                    rows.append({"when": label, "q": it.question, "a": ans, "expected": it.answer})
                model.CHAT.unload()
                model._clear_vram()
        except Exception:
            pass
        return rows
