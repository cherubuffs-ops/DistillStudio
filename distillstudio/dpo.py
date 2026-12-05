"""
Train on preference pairs with TRL's DPOTrainer.

Kept separate from distill.py so the round loop can call it without knowing how
DPO works. The student must be the only thing on the GPU when this runs (§8.10).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from . import model, preferences
from .config import ADAPTER_DIR, MANIFEST_NAME


def train_pairs(topic: str, spec, cfg, log=None, max_steps: int = 8) -> str:
    """
    Train a short DPO pass on the saved pairs for a topic.

    Returns the new adapter path, or "" if there was nothing usable or it failed.
    Never raises: a failed preference stage must not kill the whole run.
    """
    log = log or (lambda _m: None)
    pairs = preferences.load_pairs(topic)
    if len(pairs) < 4:
        log(f"Only {len(pairs)} preference pairs, so the preference stage was skipped.")
        return ""

    try:
        from datasets import Dataset
        from trl import DPOConfig, DPOTrainer
    except Exception as exc:  # noqa: BLE001
        log(f"The preference training libraries are unavailable: {exc}")
        return ""

    try:
        model.cap_vram_fraction(0.92)
        tokenizer = model.load_tokenizer(spec)
        base = model.load_base_model(spec, qlora=True, for_training=True)
        name = f"dpo-{preferences.topic_slug(topic)}_{time.strftime('%H%M%S')}"
        out = ADAPTER_DIR / name
        args = DPOConfig(
            output_dir=str(out),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=1,
            learning_rate=5e-5,
            max_steps=min(max_steps, max(2, len(pairs) // 8)),
            logging_steps=1,
            bf16=True,
            fp16=False,
            beta=0.1,
            max_length=384,
            precompute_ref_log_probs=False,
            gradient_checkpointing=True,
            report_to=[],
            save_strategy="no",
            remove_unused_columns=False,
        )
        log("Training on the preference pairs...")
        trainer = DPOTrainer(
            model=base,
            args=args,
            train_dataset=Dataset.from_list(
                [{"prompt": p["prompt"], "chosen": p["chosen"], "rejected": p["rejected"]} for p in pairs]
            ),
            processing_class=tokenizer,
            peft_config=model.build_lora_config(spec),
        )
        trainer.train()
        steps = int(trainer.state.global_step)
        loss = 0.0
        for row in reversed(trainer.state.log_history):
            if "loss" in row:
                loss = float(row["loss"])
                break
        trainer.save_model(str(out))
        manifest = {
            "name": name,
            "model_label": spec.label,
            "base_repo": spec.repo,
            "is_tiny": spec.is_tiny,
            "qlora": True,
            "mode": "dpo",
            "pairs": len(pairs),
            "steps": steps,
            "final_loss": loss,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        (out / MANIFEST_NAME).write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        del trainer
        model._clear_vram()
        log(f"Preference training finished: {steps} steps, loss {loss:.4f}.")
        return str(out)
    except Exception as exc:  # noqa: BLE001
        model._clear_vram()
        log(f"Preference training was skipped: {str(exc)[:200]}")
        return ""
