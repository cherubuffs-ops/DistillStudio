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
from dataclasses import dataclass, field
from pathlib import Path

from . import data_gen, evaluate, model
from .config import DATA_DIR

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
    base_model: str = "Qwen2.5-3B-Instruct"
    learning_rate: float = 1e-4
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
    message: str = "Idle."
    history: list[dict] = field(default_factory=list)
    stopped_reason: str = ""
    before_vs_after: list[dict] = field(default_factory=list)


class DistillJob:
    def __init__(self) -> None:
        self.state = DistillState()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._consecutive = 0

    @property
    def running(self) -> bool:
        return self.state.running

    def stop(self) -> None:
        self._stop.set()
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
        PROGRESS_PATH.write_text(
            json.dumps(
                {
                    "round": self.state.round,
                    "best_score": self.state.best_score,
                    "spent_usd": self.state.spent_usd,
                    "pairs_made": self.state.pairs_made,
                    "topic": self.state.topic,
                    "history": self.state.history,
                    "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # -- main loop --------------------------------------------------------
    def start(
        self,
        cfg: RoundConfig,
        teacher: data_gen.Teacher | None,
        chunks: list[dict],
        teacher_price_model: str = "",
    ) -> None:
        if self.state.running:
            raise RuntimeError("A distillation run is already running.")
        topic = (cfg.topic or "").strip()
        self.state = DistillState(
            running=True,
            total_rounds=int(cfg.rounds),
            topic=topic,
            message="Preparing...",
        )
        self.state.best_score = evaluate.best_score()
        prev = self.resume_state()
        # Only carry spend and history forward when they belong to this same
        # topic. A book-only run, or a different topic, starts its own totals.
        if prev and (prev.get("topic") or "") == topic:
            self.state.round = int(prev.get("round", 0))
            self.state.spent_usd = float(prev.get("spent_usd", 0.0))
            self.state.history = prev.get("history", [])
            self.state.kept_rounds = sum(1 for h in self.state.history if h.get("kept"))
        self._stop.clear()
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
        try:
            items = evaluate.load_test_set()
            if cfg.eval_items and len(items) > cfg.eval_items:
                items = items[: cfg.eval_items]

            for r in range(int(cfg.rounds)):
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
                    if have < int(cfg.pairs_target):
                        ref = list(chunks) if cfg.use_reference and chunks else None
                        job = data_gen.TopicJob()
                        job.start(
                            teacher,
                            topic,
                            target_pairs=int(cfg.pairs_target),
                            reference_chunks=ref,
                        )
                        while job.running:
                            if self._stop.is_set():
                                job.stop()
                            st.phase = f"Round {st.round}: {job.state.message}"
                            st.message = st.phase
                            time.sleep(2)
                        st.pairs_made = len(data_gen.load_topic_pairs(topic))
                        st.spent_usd += self.estimated_cost(
                            job.state.new_pairs, price_model or teacher.model
                        )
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
                st.last_score = self._score(spec_label=cfg.base_model, items=items)
                self._save()

                # ---- 3. train --------------------------------------
                st.phase = f"Round {st.round}: training"
                st.message = st.phase
                adapter = self._train(cfg, chunks)
                if adapter is None:
                    self._fail("Training did not produce an adapter.")
                    return

                # ---- 4. score the new adapter --------------------------
                st.phase = f"Round {st.round}: scoring new model"
                st.message = st.phase
                after = self._score(spec_label=cfg.base_model, items=items, adapter=adapter)

                kept = after > st.best_score + 0.01
                entry = {
                    "round": st.round,
                    "score": round(after, 2),
                    "before": round(st.last_score, 2),
                    "best": round(max(st.best_score, after if kept else st.best_score), 2),
                    "adapter": adapter,
                    "kept": kept,
                    "spent_usd": round(st.spent_usd, 3),
                    "pairs": st.pairs_made,
                    "when": time.strftime("%H:%M:%S"),
                }
                st.history.append(entry)
                evaluate.append_history(entry)

                if kept:
                    st.best_score = after
                    st.kept_rounds += 1
                    st.message = (
                        f"Round {st.round} kept: {st.last_score:.1f} -> {after:.1f}"
                    )
                else:
                    # Rolling back means not using this adapter for future rounds.
                    # The files stay on disk so nothing is lost, but the best
                    # score is unchanged so the next round must beat it.
                    st.message = (
                        f"Round {st.round} discarded: {after:.1f} did not beat "
                        f"{st.best_score:.1f}. Reverted to the previous best."
                    )
                st.before_vs_after = self._compare(items, cfg.base_model, adapter)
                self._save()

            st.phase = "Finished."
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
            self._save()

    # -- helpers ----------------------------------------------------------
    def _score(self, spec_label: str, items, adapter: str = "") -> float:
        spec = model.resolve_spec(spec_label)
        model.CHAT.load(spec, adapter)
        try:
            result = evaluate.evaluate(lambda q: model.CHAT.reply(q, [], max_new_tokens=90), items)
            return result.score
        finally:
            model.CHAT.unload()
            model._clear_vram()

    def _train(self, cfg: RoundConfig, chunks: list[dict]) -> str | None:
        spec = model.resolve_spec(cfg.base_model)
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
            )
        except Exception:
            return None

        while job.running:
            if self._stop.is_set():
                job.stop()
            self.state.message = f"{self.state.phase} · {job.state.message}"
            time.sleep(3)

        return job.state.adapter_path or None

    def _compare(self, items, spec_label: str, adapter: str) -> list[dict]:
        """Side-by-side answers for the first few items, before vs after."""
        spec = model.resolve_spec(spec_label)
        rows = []
        sample = items[:3]
        try:
            for label, adapter_path in (("before", ""), ("after", adapter)):
                model.CHAT.load(spec, adapter_path)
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
