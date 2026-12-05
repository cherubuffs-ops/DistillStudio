"""
Model engine: loading, LoRA/QLoRA setup, VRAM probing, training, chat.

Design rules this file enforces:
  * GPU only. If CUDA is unavailable we refuse to train rather than crawl on CPU.
  * bf16 everywhere it is supported.
  * Batch size is measured, not guessed: we run real forward/backward passes and
    back off until the step fits.
  * Out of memory degrades along a fixed ladder (smaller batch -> gradient
    checkpointing -> 4-bit QLoRA) and reports what changed. It does not crash.
  * torch.compile is opt-in and always falls back gracefully.
"""

from __future__ import annotations

import json
import math
import os
import random
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .config import (
    ADAPTER_DIR,
    BATCH_CANDIDATES,
    LEGACY_MANIFEST_NAME,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    MANIFEST_NAME,
    MAX_SEQ_LEN,
    MODELS,
    RUN_DIR,
    TINY_DIR,
)

SYSTEM_PROMPT = (
    "You are a helpful assistant that has studied the user's personal library. "
    "Write in a clear, natural voice and answer from the material you learned."
)

TINY_BASE_TOKENIZER = "openai-community/gpt2"


# --- Errors and guardrails --------------------------------------------------
class CpuOnlyError(RuntimeError):
    """Raised when CUDA is not usable - training must not silently run on CPU."""


def require_cuda() -> dict:
    import torch

    if not torch.cuda.is_available():
        raise CpuOnlyError(
            "PyTorch cannot see the GPU, so training would run on the CPU (about "
            "50x slower). Run tools\\gpu_check.py to diagnose before training."
        )
    props = torch.cuda.get_device_properties(0)
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    return {
        "name": torch.cuda.get_device_name(0),
        "arch": arch,
        "arch_supported": arch in torch.cuda.get_arch_list(),
        "bf16": torch.cuda.is_bf16_supported(),
        "total_gb": props.total_memory / (1024**3),
    }


def _dtype():
    import torch

    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _clear_vram() -> None:
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def vram_used_gb() -> float:
    """
    VRAM held by this process.

    The allocator's reserved figure only counts what we allocated, so it is not
    inflated by other applications (browser, desktop compositor, etc.).
    """
    import torch

    if not torch.cuda.is_available():
        return 0.0
    reserved = torch.cuda.memory_reserved() / (1024**3)
    if reserved == 0:
        # Nothing allocated yet in this process; fall back to device-wide usage.
        try:
            import pynvml

            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            return pynvml.nvmlDeviceGetMemoryInfo(handle).used / (1024**3)
        except Exception:
            return 0.0
    return reserved


def vram_peak_gb() -> float:
    import torch

    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024**3)


# --- Model specification ----------------------------------------------------
@dataclass
class ModelSpec:
    label: str
    repo: str
    params_b: float | None
    use_qlora: bool
    is_tiny: bool = False

    @property
    def is_custom(self) -> bool:
        return self.label == "Custom Hugging Face model"


def spec_from_repo(repo: str, params_b: float | None = None) -> ModelSpec:
    """
    Build a spec for any Hugging Face repo id.

    The label carries the parameter count when the catalog knows it, so the
    batch-size probe still has a sane starting guess. Precision is decided the
    same way as the Custom box: QLoRA above 2B, or whenever the size is unknown,
    because that is the safe choice on a 16 GB card.
    """
    repo = (repo or "").strip()
    if not repo or "/" not in repo:
        raise ValueError(
            f"'{repo}' is not a Hugging Face repo id in owner/name form, "
            "for example 'Qwen/Qwen2.5-3B-Instruct'."
        )
    if repo == TINY_BASE_TOKENIZER:
        return ModelSpec("Tiny from scratch (~50M)", TINY_BASE_TOKENIZER, 0.05, False, is_tiny=True)

    for label, info in MODELS.items():
        if info.get("repo") == repo:
            return resolve_spec(label)

    qlora = True if params_b is None else params_b >= 2.0
    label = repo.split("/")[-1]
    return ModelSpec(label, repo, params_b, qlora, is_tiny=False)


def resolve_spec(label: str, custom_repo: str = "", custom_params_b: float | None = None) -> ModelSpec:
    """Turn a picker choice into a concrete repo + precision plan."""
    if label not in MODELS:
        raise ValueError(f"Unknown model choice '{label}'.")

    info = MODELS[label]

    if label == "Custom Hugging Face model":
        repo = (custom_repo or "").strip()
        if not repo or "/" not in repo:
            raise ValueError(
                "Enter a Hugging Face repo id in owner/name form, "
                "for example 'meta-llama/Llama-3.2-1B-Instruct'."
            )
        params = custom_params_b
        # Unknown size: assume QLoRA above ~2B, which is the safe assumption on 16GB.
        qlora = True if params is None else params >= 2.0
        return ModelSpec(label, repo, params, qlora, is_tiny=False)

    if info["repo"] == "__tiny__":
        return ModelSpec(label, TINY_BASE_TOKENIZER, 0.05, False, is_tiny=True)

    return ModelSpec(label, info["repo"], info["params_b"], bool(info["qlora"]), is_tiny=False)


def estimate_footprint_gb(spec: ModelSpec, qlora: bool) -> float:
    """Rough VRAM estimate for the UI, not a hard limit."""
    params = spec.params_b or 3.0
    if spec.is_tiny:
        return 0.6
    weights = params * (0.55 if qlora else 2.0)          # 4-bit vs bf16
    optimiser = params * 0.02                             # LoRA adapters + Adam states
    activations = 1.8 if qlora else 2.6
    return weights + optimiser + activations


# --- Loading ----------------------------------------------------------------
def load_tokenizer(spec: ModelSpec):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(spec.repo)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def _quant_config():
    """4-bit NF4 with bf16 compute - the QLoRA recipe that fits 3B in 16GB."""
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


def load_base_model(spec: ModelSpec, qlora: bool, for_training: bool = True):
    """Load the base weights on the GPU with the right precision."""
    import torch
    from transformers import AutoModelForCausalLM

    # Refuse to spill into system RAM before allocating anything.
    cap_vram_fraction(0.92)

    dtype = _dtype()
    # Deliberately no trust_remote_code: a repo id typed into the Custom box
    # must never be able to run arbitrary Python on this machine.
    kwargs: dict[str, Any] = {}

    if spec.is_tiny:
        from transformers import LlamaConfig, LlamaForCausalLM

        tok = load_tokenizer(spec)
        cfg = LlamaConfig(
            vocab_size=len(tok),
            hidden_size=512,
            intermediate_size=1536,
            num_hidden_layers=8,
            num_attention_heads=8,
            num_key_value_heads=8,
            max_position_embeddings=MAX_SEQ_LEN,
            tie_word_embeddings=True,
            bos_token_id=tok.bos_token_id,
            eos_token_id=tok.eos_token_id,
        )
        torch.manual_seed(1234)
        model = LlamaForCausalLM(cfg)
        return model.to(device="cuda", dtype=dtype)

    if qlora:
        kwargs["quantization_config"] = _quant_config()
        kwargs["device_map"] = {"": 0}
        kwargs["dtype"] = dtype
        return AutoModelForCausalLM.from_pretrained(spec.repo, **kwargs)

    kwargs["dtype"] = dtype
    model = AutoModelForCausalLM.from_pretrained(spec.repo, **kwargs)
    model = model.to("cuda")
    if for_training:
        model.config.use_cache = False
    return model


def _attach_lora(model, spec: ModelSpec):
    """Wrap the base model in trainable LoRA adapters."""
    from peft import get_peft_model, prepare_model_for_kbit_training

    cfg = build_lora_config(spec)
    # For 4-bit models PEFT needs the base prepared so gradients reach the adapters.
    is_quantized = bool(getattr(model, "is_quantized", False)) or bool(
        getattr(getattr(model, "config", None), "_pre_quantized", False)
    )
    if is_quantized:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True
        )
    return get_peft_model(model, cfg)


def build_lora_config(spec: ModelSpec):
    from peft import LoraConfig

    if spec.is_tiny:
        # Tiny model: adapt attention only, keeps the experiment cheap.
        return LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "v_proj"],
        )

    return LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )


# --- Dataset ----------------------------------------------------------------
def _split_prompt_completion(text: str) -> tuple[str, str]:
    """Take roughly the first third as prompts, rest as the target continuation."""
    if len(text) < 400:
        return "", text
    target = max(120, len(text) // 3)
    cut = text.find(". ", target)
    if cut == -1 or cut > target * 2:
        cut = target
    else:
        cut += 1
    return text[:cut].strip(), text[cut:].strip()


def build_sft_dataset(chunks: list[dict], tokenizer, spec: ModelSpec) -> list[dict]:
    """
    Conversational examples in the model's own chat template.
    For the tiny model, plain text is used instead (no chat format).
    """
    rows: list[dict] = []
    for ch in chunks:
        text = ch["text"]
        book = ch.get("book", "the library")

        if spec.is_tiny:
            rows.append({"text": text})
            continue

        prompt, completion = _split_prompt_completion(text)
        if not completion.strip():
            continue
        if prompt:
            user = (
                f'Here is a passage from "{book}" in my library. '
                f"Continue it in the same voice:\n\n{prompt}"
            )
            assistant = completion
        else:
            user = f'Write a short passage in the style of "{book}" from my library.'
            assistant = text
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": assistant},
                ]
            }
        )
    return rows


def build_qa_dataset(
    spec: ModelSpec,
    general_fraction: float = 0.30,
    general_limit: int = 4000,
    topic: str = "",
) -> tuple[list[dict], dict]:
    """
    Build an assistant-style training set: topic or library Q&A plus general instructions.

    Returns (rows, stats). This is the recommended path - it preserves the
    model's ability to answer questions instead of turning it into a book
    continuation engine. When topic is set, only that topic's questions are used.
    """
    from . import data_gen

    topic = (topic or "").strip()
    if topic:
        pairs = data_gen.load_topic_pairs(topic)
    else:
        pairs = data_gen.load_all_pairs()
    general = data_gen.general_instruction_rows(limit=general_limit) if general_fraction > 0 else []

    if spec.is_tiny:
        # The tiny model has no chat template; train it on the answers as prose.
        rows = [{"text": data_gen.assistant_text(p)} for p in pairs]
        rows += [{"text": g["response"]} for g in general]
        random.shuffle(rows)
        stats = {"library": len(pairs), "general": len(general), "rows": len(rows), "mode": "qa-prose"}
        return rows, stats

    rows = data_gen.build_training_rows(
        pairs, general, SYSTEM_PROMPT, general_fraction=general_fraction
    )
    stats = {
        "library": len(pairs),
        "general": len(rows) - len(pairs) if rows else 0,
        "rows": len(rows),
        "mode": "qa-chat",
    }
    return rows, stats


def _to_hf_dataset(rows: list[dict]):
    from datasets import Dataset

    return Dataset.from_list(rows)


# --- VRAM hard cap ----------------------------------------------------------
_vram_cap_gb: float = 0.0


def free_vram_gb() -> float:
    """GPU memory no program is using right now."""
    import torch

    if not torch.cuda.is_available():
        return 0.0
    try:
        import pynvml

        pynvml.nvmlInit()
        info = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0))
        return info.free / (1024**3)
    except Exception:
        try:
            free, _total = torch.cuda.mem_get_info()
            return free / (1024**3)
        except Exception:
            return 0.0


def cap_vram_fraction(fraction: float = 0.94) -> str:
    """
    Stop CUDA from spilling into system RAM.

    Windows + current NVIDIA drivers allow a process to allocate past physical
    VRAM by borrowing system memory over PCIe ("sysmem fallback"). That does not
    raise an error - it just runs ~20x slower and pins your RAM. Capping the
    caching allocator makes PyTorch raise a clean OutOfMemoryError at the VRAM
    boundary instead, which is what lets the fallback ladder work.

    The cap is based on memory *currently free*, not total capacity: the browser
    and desktop already hold a gigabyte or so, and a cap computed from the total
    would let PyTorch allocate right to the physical edge and trip over it.
    """
    import torch

    if not torch.cuda.is_available():
        return "CUDA unavailable; no VRAM cap applied."

    try:
        total_bytes = torch.cuda.get_device_properties(0).total_memory
        total_gb = total_bytes / (1024**3)

        # How much is already taken by other applications?
        others_gb = 0.0
        try:
            import pynvml

            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            # Subtract what this process is already holding.
            own = torch.cuda.memory_reserved()
            others_gb = max(0.0, (info.used - own)) / (1024**3)
        except Exception:
            others_gb = 1.2  # conservative default

        headroom_gb = 0.5  # leave a little for the driver and fragmentation
        usable_gb = total_gb - others_gb - headroom_gb
        usable_gb = max(usable_gb, total_gb * 0.5)
        frac = min(usable_gb / total_gb, fraction)

        torch.cuda.set_per_process_memory_fraction(frac, 0)
        global _vram_cap_gb
        _vram_cap_gb = total_gb * frac
        return (
            f"VRAM capped at {total_gb * frac:.1f} GB "
            f"({frac:.0%} of {total_gb:.1f} GB, after {others_gb:.1f} GB used by other apps) "
            "so training cannot spill into system RAM."
        )
    except Exception as exc:  # noqa: BLE001
        return f"Could not cap VRAM usage ({exc}); continuing without a cap."


# --- Batch size estimate ----------------------------------------------------
def realistic_seq_len(rows: list[dict], tokenizer, cap: int = MAX_SEQ_LEN) -> int:
    """
    Length of a typical training example, rounded up.

    Probing memory with the *maximum* possible length badly overestimates the
    requirement: attention cost grows with length squared and the output layer
    grows linearly, so a 1024-token probe asks for several times the memory of
    the ~300-token examples a book library actually produces.
    """
    import random

    if not rows:
        return min(256, cap)

    sample = rows[: min(len(rows), 200)]
    lengths: list[int] = []
    for row in sample:
        try:
            if "text" in row:
                ids = tokenizer(row["text"], truncation=True, max_length=cap)["input_ids"]
            else:
                ids = tokenizer.apply_chat_template(
                    row["messages"], tokenize=True, add_generation_prompt=False
                )
            lengths.append(len(ids))
        except Exception:
            continue
    if not lengths:
        return min(384, cap)

    lengths.sort()
    p95 = lengths[int(len(lengths) * 0.95) - 1]
    # Round up to a tidy multiple so the probe is a little conservative.
    return min(cap, max(128, ((p95 + 63) // 64) * 64))


def estimate_batch_size(model, seq_len: int) -> int:
    """
    Work out a starting batch size from the model's own shape instead of
    guessing large and burning minutes on failed attempts.

    Calibrated against a measured run on a 16 GB Blackwell card: Qwen2.5-1.5B
    at 1024 tokens held batch 8 in roughly 11 GB.
    """
    import torch

    cfg = getattr(model, "config", None)
    layers = getattr(cfg, "num_hidden_layers", 24) or 24
    hidden = getattr(cfg, "hidden_size", 1536) or 1536
    inter = getattr(cfg, "intermediate_size", 4 * hidden) or 4 * hidden

    # Calibrated against measured runs on a 16 GB Blackwell card:
    # Qwen2.5-1.5B with LoRA at 384 tokens needs 2.43 GB per sample, which is
    # 19 bytes for every layer x token x (MLP width + 2 x hidden) unit. The MLP
    # activations dominate here, not attention - note the MLP width is ~6x the
    # hidden size in Qwen2.5, so using hidden_size alone underestimates badly.
    per_sample_gb = (layers * seq_len * (inter + 2 * hidden) * 19) / 1e9

    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    allowed_gb = _vram_cap_gb if _vram_cap_gb > 0 else total_gb - 1.7
    weights_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9

    budget_gb = max(allowed_gb - weights_gb - 1.0, 0.5)
    guess = int(budget_gb / max(per_sample_gb, 1e-6))
    return max(1, min(guess, 64))


def _attempt_step(model, batch: int, seq_len: int, vocab_size: int = 150000) -> float:
    """
    One real forward+backward pass.

    The tokens must span the model's real vocabulary. Random ids from a tiny
    range (the old `randint(0, 1000)`) hit only a handful of rows of the output
    layer, producing a nonsense loss around 10, which means huge gradients and an
    inflated memory measurement - the probe then wrongly concluded only batch 1
    fit. Sampling across the full vocab gives a realistic loss and a realistic
    memory footprint.

    Kept as its own function so every tensor it creates is released the moment it
    returns - including on failure. Holding them in the caller's exception
    handler was leaking VRAM between retries.
    """
    import torch

    ids = torch.randint(0, vocab_size, (batch, seq_len), device="cuda", dtype=torch.long)
    with torch.autocast("cuda", dtype=_dtype()):
        out = model(input_ids=ids, labels=ids)
        loss = out.loss.item()
        out.loss.backward()
    model.zero_grad(set_to_none=True)
    return loss


def probe_batch_size(
    model,
    seq_len: int,
    candidates: list[int] | None = None,
    log: Callable[[str], None] | None = None,
) -> tuple[int, bool]:
    """
    Confirm the estimated batch size with real passes, stepping down ~10% at a
    time so a near-miss costs one attempt rather than halving to half the size.

    Returns (batch_size, gradient_checkpointing_needed).
    """
    import torch

    log = log or (lambda _m: None)
    vocab = int(getattr(getattr(model, "config", None), "vocab_size", 150000) or 150000)
    batch = estimate_batch_size(model, seq_len)
    log(f"Starting batch size {batch} for {seq_len} tokens on this GPU. Verifying...")

    for attempt in range(24):
        # The attempt runs in its own call, and the out-of-memory condition is
        # handled *outside* the except block. While a frame is still on the
        # exception's traceback its tensors stay alive, so clearing VRAM inside
        # the handler would free nothing and every retry would start lower.
        failed = False
        try:
            _attempt_step(model, batch, seq_len, vocab_size=vocab)
        except torch.cuda.OutOfMemoryError:
            failed = True
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            failed = True

        if not failed:
            log(f"Batch size {batch} confirmed.")
            return batch, False

        _clear_vram()
        if batch == 1:
            break
        new_batch = max(1, int(batch * 0.85))
        log(f"Batch {batch} did not fit in VRAM. Trying {new_batch}.")
        batch = new_batch

    log("Batch 1 did not fit. Turning on gradient checkpointing to save VRAM.")
    try:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    except Exception:
        pass
    return 1, True


# --- Training ---------------------------------------------------------------
@dataclass
class TrainState:
    running: bool = False
    finished: bool = False
    failed: bool = False
    message: str = "Idle."
    step: int = 0
    total_steps: int = 0
    loss: float = float("nan")
    loss_history: list[dict] = field(default_factory=list)
    tokens_per_sec: float = 0.0
    batch_size: int = 0
    grad_checkpointing: bool = False
    qlora: bool = False
    sample: str = ""
    elapsed: float = 0.0
    changes: list[str] = field(default_factory=list)
    adapter_path: str = ""
    error_trace: str = ""


class TrainJob:
    """Runs a fine-tune on a background thread and exposes live state."""

    def __init__(self) -> None:
        self.state = TrainState()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._trainer = None

    # -- public ------------------------------------------------------------
    def start(
        self,
        spec: ModelSpec,
        chunks: list[dict],
        epochs: float = 1.0,
        lr: float = 1e-4,
        use_compile: bool = False,
        sample_every_s: float = 90.0,
        resume_adapter: str = "",
        raw_text_mode: bool = False,
        general_fraction: float = 0.30,
        topic: str = "",
    ) -> None:
        if self.state.running:
            raise RuntimeError("A training run is already in progress.")
        self.state = TrainState(running=True, message="Starting...")
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            args=(
                spec, chunks, epochs, lr, use_compile, sample_every_s,
                resume_adapter, raw_text_mode, general_fraction, topic,
            ),
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.state.message = "Stopping after the current step..."

    @property
    def running(self) -> bool:
        return self.state.running

    # -- internals ---------------------------------------------------------
    def _log(self, msg: str) -> None:
        self.state.message = msg

    def _run(
        self, spec, chunks, epochs, lr, use_compile, sample_every_s,
        resume_adapter, raw_text_mode, general_fraction, topic="",
    ) -> None:
        try:
            info = require_cuda()
            if not info["arch_supported"]:
                raise RuntimeError(
                    f"This PyTorch build has no native kernels for {info['arch']}. "
                    "Install torch built for CUDA 12.8 or newer."
                )
            # Release anything left reserved by a previous run *before* the VRAM
            # cap is calculated. Cached blocks count against
            # set_per_process_memory_fraction, so a stale cache makes a fresh run
            # believe it has almost no memory and collapse to batch size 1.
            _clear_vram()
            self._plan_and_train(
                spec, chunks, epochs, lr, use_compile, sample_every_s,
                resume_adapter, raw_text_mode, general_fraction, topic,
            )
        except Exception as exc:  # noqa: BLE001 - surfaced in the UI
            self.state.failed = True
            self.state.error_trace = traceback.format_exc()
            self.state.message = f"Training failed: {exc}"
        finally:
            self.state.running = False
            self.state.finished = not self.state.failed

    def _plan_and_train(
        self, spec, chunks, epochs, lr, use_compile, sample_every_s,
        resume, raw_text_mode, general_fraction, topic="",
    ) -> None:
        """Try progressively safer settings until a run completes."""
        attempts: list[dict] = [
            {
                "qlora": spec.use_qlora,
                "grad_ckpt": None,  # measured
                "batch": None,      # measured
                "compile": use_compile,
            }
        ]
        # OOM ladder, in order of least to most invasive.
        attempts.append({"qlora": spec.use_qlora, "grad_ckpt": True, "batch": 1, "compile": False})
        if not spec.use_qlora and not spec.is_tiny:
            attempts.append({"qlora": True, "grad_ckpt": True, "batch": 1, "compile": False})

        last_error = ""
        for i, plan in enumerate(attempts):
            if self._stop.is_set():
                self.state.message = "Stopped by user."
                return

            if i > 0:
                note = (
                    "Ran out of VRAM. Retrying with "
                    + ("4-bit QLoRA, " if plan["qlora"] and not spec.use_qlora else "")
                    + f"batch size {plan['batch']}, gradient checkpointing on."
                )
                self.state.changes.append(note)
                self._log(note)

            # Same rule as the batch probe: handle the failure outside the
            # except block so the traceback cannot keep the failed graph alive.
            failed = False
            try:
                self._train_once(
                    spec,
                    chunks,
                    epochs,
                    lr,
                    plan["qlora"],
                    plan["grad_ckpt"],
                    plan["batch"],
                    plan["compile"],
                    sample_every_s,
                    resume,
                    raw_text_mode,
                    general_fraction,
                    topic,
                )
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)
                oom = "out of memory" in last_error.lower() or "OutOfMemory" in type(exc).__name__
                if not oom:
                    raise
                failed = True

            if not failed:
                return

            _clear_vram()
            self._log("Out of VRAM. Trying the next safety setting...")

        raise RuntimeError(
            f"Training could not fit in VRAM after every fallback. Last error: {last_error}"
        )

    def _train_once(
        self,
        spec,
        chunks,
        epochs,
        lr,
        qlora,
        grad_ckpt,
        batch,
        use_compile,
        sample_every_s,
        resume_adapter,
        raw_text_mode,
        general_fraction,
        topic="",
    ) -> None:
        import torch
        from transformers import TrainerCallback
        from trl import SFTConfig, SFTTrainer

        from .gpu import RateMeter

        self.state.qlora = qlora
        self._log("Loading tokenizer...")
        tokenizer = load_tokenizer(spec)

        self._log(f"Loading {spec.repo} on the GPU" + (" in 4-bit QLoRA" if qlora else " in bf16") + "...")
        started = time.perf_counter()
        model = load_base_model(spec, qlora=qlora)

        # --- build the dataset -------------------------------------------
        if raw_text_mode:
            rows = build_sft_dataset(chunks, tokenizer, spec)
            self.state.changes.append(
                "Raw text mode: training on book prose directly. This imitates "
                "writing style but can make the model forget how to answer questions."
            )
            self._log(f"Raw text mode: {len(rows)} prose examples.")
        else:
            rows, stats = build_qa_dataset(
                spec, general_fraction=general_fraction, topic=topic
            )
            if not rows:
                if (topic or "").strip():
                    raise RuntimeError(
                        f"No questions yet for “{topic.strip()}”. "
                        "Generate them from the topic before training."
                    )
                raise RuntimeError(
                    "No Q&A data yet. Open the Distill tab and generate questions "
                    "from a topic first, or switch on 'Raw text mode' to train on "
                    "the prose directly."
                )
            source = f"topic “{topic.strip()}”" if (topic or "").strip() else "library"
            self.state.changes.append(
                f"Q&A mode: {stats['library']} {source} answers + "
                f"{stats['general']} general examples "
                f"({stats['general'] / max(stats['rows'], 1):.0%} general)."
            )
            self._log(f"Prepared {len(rows)} chat examples.")

        if not rows:
            raise RuntimeError("The library produced no usable training rows.")
        dataset = _to_hf_dataset(rows)

        # --- measure batch size ------------------------------------------
        # --- attach LoRA first, then measure ------------------------------
        # Probing the bare model measures a much heavier job than real
        # training: without LoRA, PyTorch builds gradients for all 1.5B
        # parameters. Wrapping first means the measurement matches the work.
        resume_path = Path(resume_adapter) if resume_adapter else None
        if resume_path is not None and resume_path.is_dir():
            from peft import PeftModel, prepare_model_for_kbit_training

            self._log("Continuing from the best saved adapter...")
            quantized = bool(getattr(model, "is_quantized", False))
            if quantized:
                model = prepare_model_for_kbit_training(
                    model, use_gradient_checkpointing=True
                )
            model = PeftModel.from_pretrained(model, str(resume_path), is_trainable=True)
        else:
            self._log("Attaching LoRA adapters...")
            model = _attach_lora(model, spec)

        probe_len = realistic_seq_len(rows, tokenizer)
        if batch is None or grad_ckpt is None:
            if hasattr(model, "gradient_checkpointing_disable"):
                try:
                    model.gradient_checkpointing_disable()
                except Exception:
                    pass
            measured_batch, measured_gc = probe_batch_size(
                model, probe_len, log=self._log
            )
            batch = batch or measured_batch
            grad_ckpt = measured_gc if grad_ckpt is None else grad_ckpt
            self.state.changes.append(
                f"Batch size {batch} chosen for {probe_len}-token examples "
                + (
                    f"(the longest this topic produces)."
                    if (topic or "").strip()
                    else "(the longest your library produces)."
                )
            )

        self.state.batch_size = int(batch)
        self.state.grad_checkpointing = bool(grad_ckpt)

        if grad_ckpt:
            try:
                model.gradient_checkpointing_enable()
                model.enable_input_require_grads()
            except Exception:
                self.state.changes.append("Gradient checkpointing was unavailable and is off.")
        elif hasattr(model, "gradient_checkpointing_disable"):
            try:
                model.gradient_checkpointing_disable()
            except Exception:
                pass

        # --- compile (optional) ------------------------------------------
        compiled = False
        if use_compile:
            try:
                self._log("Compiling the model with torch.compile (first run is slow)...")
                model = torch.compile(model)
                compiled = True
                self.state.changes.append("torch.compile enabled (~20% faster, slower first step).")
            except Exception as exc:  # noqa: BLE001
                self.state.changes.append(
                    f"torch.compile failed on this Windows setup and was skipped: {exc}"
                )
                compiled = False

        # Estimate steps for the progress bar.
        eff_batch = max(1, int(batch))
        steps_per_epoch = math.ceil(len(rows) / eff_batch)
        total_steps = max(1, int(steps_per_epoch * epochs))

        args = SFTConfig(
            output_dir=str(RUN_DIR / f"run_{int(time.time())}"),
            per_device_train_batch_size=eff_batch,
            gradient_accumulation_steps=1,
            num_train_epochs=float(epochs),
            max_steps=total_steps,
            learning_rate=float(lr),
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
            logging_steps=1,
            save_strategy="no",
            report_to=[],
            bf16=True,
            fp16=False,
            max_length=MAX_SEQ_LEN,
            packing=False,
            gradient_checkpointing=bool(grad_ckpt),
            gradient_checkpointing_kwargs={"use_reentrant": False},
            optim="adamw_torch",
            dataloader_num_workers=0,
            remove_unused_columns=False,
            completion_only_loss=not spec.is_tiny,
            logging_first_step=True,
            disable_tqdm=True,
        )
        if spec.is_tiny:
            args.dataset_text_field = "text"

        rate = RateMeter()
        state = self.state
        state.total_steps = total_steps
        state.sample = ""

        job = self

        class LiveCallback(TrainerCallback):
            """Pushes metrics into UI state and generates sample text on a timer."""

            def __init__(self) -> None:
                # Start "due immediately" so the sample box fills on step 1
                # rather than staying empty on short runs.
                self.last_sample = time.perf_counter() - sample_every_s

            def on_log(self, args_, state_, control, logs=None, **kwargs):  # noqa: ANN001
                if not logs:
                    return
                if "loss" in logs:
                    loss = float(logs["loss"])
                    job.state.loss = loss
                    job.state.step = int(state_.global_step)
                    job.state.elapsed = time.perf_counter() - started
                    job.state.loss_history.append(
                        {"step": int(state_.global_step), "loss": loss}
                    )
                    secs = logs.get("train_runtime")
                    if secs is None and state_.global_step > 0:
                        secs = job.state.elapsed
                if state_.global_step and "learning_rate" not in logs:
                    pass

            def on_step_end(self, args_, state_, control, **kwargs):  # noqa: ANN001
                job.state.step = int(state_.global_step)
                job.state.elapsed = time.perf_counter() - started
                # tokens/sec from tokens actually processed this step
                processed = eff_batch * MAX_SEQ_LEN
                job.state.tokens_per_sec = rate.update(processed)

                if job._stop.is_set():
                    control.should_training_stop = True
                    return

                if time.perf_counter() - self.last_sample >= sample_every_s:
                    self.last_sample = time.perf_counter()
                    try:
                        job.state.sample = _generate_sample(
                            job._trainer.model if job._trainer else kwargs.get("model"),
                            tokenizer,
                            spec,
                        )
                    except Exception as exc:  # noqa: BLE001
                        job.state.sample = f"(sample generation skipped: {exc})"
                return

        # --- train -------------------------------------------------------
        self._log("Starting training...")
        trainer = SFTTrainer(
            model=model,
            args=args,
            train_dataset=dataset,
            processing_class=tokenizer,
            callbacks=[LiveCallback()],
        )
        self._trainer = trainer
        state.total_steps = max(total_steps, 1)
        trainer.train()

        # --- save --------------------------------------------------------
        self._log("Saving adapter...")
        name = f"{_safe_name(spec.label)}_{time.strftime('%Y%m%d_%H%M%S')}"
        out = ADAPTER_DIR / name
        trainer.save_model(str(out))
        manifest = {
            "name": name,
            "model_label": spec.label,
            "base_repo": spec.repo,
            "is_tiny": spec.is_tiny,
            "qlora": qlora,
            "batch_size": int(batch),
            "grad_checkpointing": bool(grad_ckpt),
            "compiled": compiled,
            "epochs": float(epochs),
            "lr": float(lr),
            "steps": int(state.step),
            "final_loss": state.loss,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        (out / MANIFEST_NAME).write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        state.adapter_path = str(out)
        state.step = trainer.state.global_step
        state.message = (
            f"Done. {state.step} steps, final loss {state.loss:.4f}. Saved as '{name}'."
        )
        del trainer
        self._trainer = None
        _clear_vram()


def _safe_name(label: str) -> str:
    keep = [c if (c.isalnum() or c in "-_") else "-" for c in label]
    return "".join(keep).strip("-").lower()


# --- Sampling ---------------------------------------------------------------
def _generate_sample(model, tokenizer, spec: ModelSpec, max_new_tokens: int = 90) -> str:
    """Short generation used by the live sample box during training."""
    import torch

    prompts = [
        "Write a sentence in the voice of the books you are learning from:",
        "Once upon a time",
        "The most important thing to understand is",
    ]
    import random

    user = random.choice(prompts)
    if spec.is_tiny:
        text = user
    else:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    was_training = model.training
    model.eval()
    try:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(
            model.device
        )
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.8,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        generated = out[0][inputs["input_ids"].shape[-1]:]
        return tokenizer.decode(generated, skip_special_tokens=True).strip()
    finally:
        if was_training:
            model.train()


# --- Saved adapters ---------------------------------------------------------
def adapter_manifest(adapter_path: str | Path) -> Path | None:
    """
    The manifest inside an adapter folder, under either its new or old name.

    Existing adapters still use the old filename, so both are checked rather
    than renaming files on disk.
    """
    folder = Path(adapter_path)
    for name in (MANIFEST_NAME, LEGACY_MANIFEST_NAME):
        candidate = folder / name
        if candidate.exists():
            return candidate
    return None


def list_adapters() -> list[dict]:
    items = []
    seen: set[str] = set()
    for name in (MANIFEST_NAME, LEGACY_MANIFEST_NAME):
        for manifest in sorted(ADAPTER_DIR.glob(f"*/{name}")):
            folder = str(manifest.parent)
            if folder in seen:
                continue
            seen.add(folder)
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
                data["path"] = folder
                items.append(data)
            except Exception:
                continue
    items.sort(key=lambda d: d.get("created", ""), reverse=True)
    return items


def delete_adapter(path: str) -> None:
    import shutil

    p = Path(path)
    if p.exists() and p.parent == ADAPTER_DIR:
        shutil.rmtree(p, ignore_errors=True)


# --- Chat -------------------------------------------------------------------
class ChatModel:
    """Holds one loaded model so chat does not reload every message."""

    def __init__(self) -> None:
        self.model = None
        self.tokenizer = None
        self.spec: ModelSpec | None = None
        self.adapter_path = ""
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self.model is not None

    @property
    def description(self) -> str:
        if not self.loaded or self.spec is None:
            return "No model loaded."
        name = Path(self.adapter_path).name if self.adapter_path else "base model"
        return f"{self.spec.label} + {name}" if self.adapter_path else self.spec.label

    def load(self, spec: ModelSpec, adapter_path: str = "", qlora: bool | None = None) -> str:
        import torch
        from peft import PeftModel

        require_cuda()
        with self._lock:
            self.unload()
            if qlora is None:
                qlora = spec.use_qlora
            if adapter_path:
                manifest = adapter_manifest(adapter_path)
                if manifest is not None:
                    try:
                        qlora = bool(json.loads(manifest.read_text(encoding="utf-8")).get("qlora", qlora))
                    except Exception:
                        pass
            self.tokenizer = load_tokenizer(spec)
            model = load_base_model(spec, qlora=qlora, for_training=False)
            if adapter_path:
                model = PeftModel.from_pretrained(model, adapter_path)
            model.eval()
            model.config.use_cache = True
            self.model = model
            self.spec = spec
            self.adapter_path = adapter_path
            torch.cuda.empty_cache()
            return self.description

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        self.spec = None
        self.adapter_path = ""
        _clear_vram()

    def reply(
        self,
        message: str,
        history: list[dict],
        max_new_tokens: int = 320,
        deterministic: bool = False,
    ) -> str:
        import torch

        if not self.loaded:
            raise RuntimeError("Load a model first (Chat tab -> Load).")
        assert self.spec is not None

        with self._lock:
            if self.spec.is_tiny:
                # Tiny model has no chat template: stitch the turns into prose.
                convo = "\n".join(
                    f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
                    for m in history[-6:]
                )
                prompt = f"{convo}\nUser: {message}\nAssistant:"
            else:
                messages = [{"role": "system", "content": SYSTEM_PROMPT}]
                for m in history[-8:]:
                    if m.get("role") in ("user", "assistant") and m.get("content"):
                        messages.append({"role": m["role"], "content": m["content"]})
                messages.append({"role": "user", "content": message})
                prompt = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )

            inputs = self.tokenizer(
                prompt, return_tensors="pt", truncation=True, max_length=MAX_SEQ_LEN
            ).to(self.model.device)

            with torch.no_grad():
                # Scoring must be repeatable. Sampling at a fixed temperature
                # made the same model score 61.8 and 66.0 on the same quiz,
                # because the wording of every answer changed. Greedy decoding
                # for the quiz keeps before/after differences about learning.
                if deterministic:
                    out = self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        repetition_penalty=1.12,
                        pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                    )
                else:
                    out = self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.9,
                        repetition_penalty=1.12,
                        pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                    )
            new_tokens = out[0][inputs["input_ids"].shape[-1]:]
            return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


CHAT = ChatModel()
