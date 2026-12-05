"""
Build at least 100 preference pairs, run a short DPO train, and score before/after.

The student is unloaded before the teacher ranks anything.

Run:  .venv\\Scripts\\python.exe tools\\dpo_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distillstudio import data_gen, evaluate, model, preferences  # noqa: E402


def _check_parser() -> None:
    assert preferences.parse_winner('{"winner": "A", "reason": "clearer"}') == "A"
    assert preferences.parse_winner('{"winner": "B", "reason": "more accurate"}') == "B"
    assert preferences.parse_winner("nope") is None
    print("parser ok")


def _sample(topic: str, questions: list[str], n: int = 2) -> list[dict]:
    path = preferences.pref_dir(topic) / "samples.jsonl"
    done: dict[str, list[str]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            done[row["question"]] = row["answers"]
    todo = [q for q in questions if q not in done or len(done[q]) < n]
    if not todo:
        return [{"question": q, "answers": done[q]} for q in questions if q in done]

    spec = model.resolve_spec("Qwen2.5-1.5B-Instruct")
    free = model.free_vram_gb()
    print(f"free VRAM before sampling: {free:.2f} GB", flush=True)
    model.CHAT.load(spec, "", qlora=True)
    try:
        with path.open("a", encoding="utf-8") as handle:
            for i, question in enumerate(todo, 1):
                answers = []
                for _ in range(n):
                    answers.append(model.CHAT.reply(question, [], max_new_tokens=80))
                done[question] = answers
                handle.write(json.dumps({"question": question, "answers": answers}, ensure_ascii=False) + "\n")
                handle.flush()
                if i % 10 == 0 or i == len(todo):
                    print(f"sampled {i}/{len(todo)}", flush=True)
    finally:
        model.CHAT.unload()
        model._clear_vram()
    return [{"question": q, "answers": done[q]} for q in questions if q in done]


def _rank(topic: str, samples: list[dict], teacher) -> int:
    existing = {row["prompt"] for row in preferences.load_pairs(topic)}
    made = len(existing)
    for row in samples:
        if made >= 100:
            break
        question = row["question"]
        if question in existing:
            continue
        answers = row["answers"]
        if len(answers) < 2:
            continue
        pair = preferences.rank_pair(teacher, question, answers[0], answers[1])
        if pair is None:
            continue
        preferences.append_pair(topic, pair)
        made += 1
        if made % 10 == 0:
            print(f"ranked {made}", flush=True)
    return made


def _score(topic: str, adapter: str, teacher) -> evaluate.ScoreReport:
    items = evaluate.load_topic_test(topic)
    if not items:
        raise RuntimeError("Held-out test is missing. Run the eval check first.")
    spec = model.resolve_spec("Qwen2.5-1.5B-Instruct")
    model.CHAT.load(spec, adapter, qlora=True)
    replies = []
    try:
        for item in items:
            replies.append(model.CHAT.reply(item.question, [], max_new_tokens=120))
    finally:
        model.CHAT.unload()
        model._clear_vram()
    return evaluate.score_answers(items, replies, teacher)


def _train(topic: str) -> dict:
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    pairs = preferences.load_pairs(topic)
    spec = model.resolve_spec("Qwen2.5-1.5B-Instruct")
    model.cap_vram_fraction(0.92)
    tokenizer = model.load_tokenizer(spec)
    base = model.load_base_model(spec, qlora=True, for_training=True)
    out = model.ADAPTER_DIR / f"dpo-{preferences.topic_slug(topic)}"
    args = DPOConfig(
        output_dir=str(out),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=5e-5,
        max_steps=6,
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
    trainer = DPOTrainer(
        model=base,
        args=args,
        train_dataset=Dataset.from_list(pairs),
        processing_class=tokenizer,
        peft_config=model.build_lora_config(spec),
    )
    failed = False
    error = ""
    try:
        trainer.train()
    except Exception as exc:  # noqa: BLE001
        error = str(exc)
        failed = "out of memory" in error.lower() or "OutOfMemory" in type(exc).__name__
        if not failed:
            raise
    if failed:
        model._clear_vram()
        raise RuntimeError(f"DPO ran out of VRAM: {error[:300]}")
    trainer.save_model(str(out))
    loss = 0.0
    for row in reversed(trainer.state.log_history):
        if "loss" in row:
            loss = float(row["loss"])
            break
        if "train_loss" in row:
            loss = float(row["train_loss"])
            break
    steps = int(trainer.state.global_step)
    del trainer
    model._clear_vram()
    return {"adapter": str(out), "loss": loss, "steps": steps}


def main() -> int:
    _check_parser()
    topic = "medieval history"
    teacher = data_gen.Teacher("http://127.0.0.1:1234/v1", "", "local")
    names = teacher.list_models()
    if not names:
        print("FAIL: no teacher")
        return 1
    teacher = data_gen.Teacher("http://127.0.0.1:1234/v1", names[0], "local")
    questions = [pair.question for pair in data_gen.load_topic_pairs(topic)[:120]]
    print(f"questions available: {len(questions)}", flush=True)

    print("scoring base model before DPO", flush=True)
    before = _score(topic, "", teacher)
    print(f"before topic={before.topic_score:.2f} general={before.general_score:.2f}", flush=True)

    print("sampling student answers", flush=True)
    samples = _sample(topic, questions, n=2)
    print(f"sampled questions: {len(samples)}", flush=True)
    print("ranking with the teacher", flush=True)
    count = _rank(topic, samples, teacher)
    print(f"preference pairs: {count}", flush=True)
    if count < 100:
        print("FAIL: fewer than 100 pairs")
        return 1

    print("training DPO", flush=True)
    trained = _train(topic)
    print(f"dpo steps={trained['steps']} loss={trained['loss']:.4f}", flush=True)

    print("scoring adapter", flush=True)
    after = _score(topic, trained["adapter"], teacher)
    print(f"after topic={after.topic_score:.2f} general={after.general_score:.2f}", flush=True)
    kept = after.topic_score > before.topic_score + 0.01
    print(f"kept={kept}", flush=True)
    summary = {
        "before": before.topic_score,
        "after": after.topic_score,
        "before_general": before.general_score,
        "after_general": after.general_score,
        "pairs": count,
        "steps": trained["steps"],
        "loss": trained["loss"],
        "kept": kept,
        "adapter": trained["adapter"] if kept else "",
    }
    (preferences.pref_dir(topic) / "dpo_result.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
