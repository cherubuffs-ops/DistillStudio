"""
Score the base model twice on one held-out quiz.

The student answers once. The teacher grades those same answers twice.
The two topic scores must land within 3 points, and no quiz question may
be in the training set.

Run:  .venv\\Scripts\\python.exe tools\\eval_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distillstudio import data_gen, evaluate, model  # noqa: E402
from distillstudio.curriculum import question_key  # noqa: E402


def main() -> int:
    topic = "medieval history"
    teacher = data_gen.Teacher("http://127.0.0.1:1234/v1", "", "local")
    names = teacher.list_models()
    if not names:
        print("FAIL: LM Studio returned no models.")
        return 1
    teacher = data_gen.Teacher("http://127.0.0.1:1234/v1", names[0], "local")
    print(f"teacher: {teacher.model}")

    items = evaluate.ensure_topic_test(topic, teacher, n_open=6, n_short=4)
    topic_items = [item for item in items if item.group == "topic"]
    training = data_gen.load_topic_pairs(topic)
    train_keys = {question_key(pair.question) for pair in training}
    leaked = [item.question for item in topic_items if question_key(item.question) in train_keys]
    print(f"held-out topic questions: {len(topic_items)}")
    print(f"general questions: {sum(1 for item in items if item.group == 'general')}")
    print(f"training questions after the filter: {len(training)}")
    print(f"test questions found in training: {len(leaked)}")
    if leaked:
        print("FAIL: a test question leaked into training")
        for question in leaked:
            print(" -", question)
        return 1

    spec = model.resolve_spec("Qwen2.5-1.5B-Instruct")
    free = model.free_vram_gb()
    use_qlora = free < 8.0
    print(f"free VRAM: {free:.2f} GB · answering in {'4-bit' if use_qlora else 'bf16'}")
    model.CHAT.load(spec, "", qlora=use_qlora)
    replies: list[str] = []
    try:
        for item in items:
            replies.append(model.CHAT.reply(item.question, [], max_new_tokens=180))
            print(f"answered {len(replies)}/{len(items)}", flush=True)
    finally:
        model.CHAT.unload()
        model._clear_vram()

    first = evaluate.score_answers(items, replies, teacher)
    print(f"score 1 topic={first.topic_score:.2f} general={first.general_score:.2f}")
    second = evaluate.score_answers(items, replies, teacher)
    print(f"score 2 topic={second.topic_score:.2f} general={second.general_score:.2f}")
    gap = abs(first.topic_score - second.topic_score)
    print(f"gap: {gap:.2f}")
    ok = gap <= 3.0 and len(topic_items) >= 8
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
