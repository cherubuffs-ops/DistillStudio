r"""
Load the newest saved adapter and talk to it. Proves the save/load path works.

Run:  .venv\Scripts\python.exe tools\chat_test.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distillstudio import model as M  # noqa: E402

QUESTIONS = [
    "What is the triangle defense in basketball?",
    "Summarise what you learned from my library.",
    "Write a short passage in the style of my books.",
]


def main() -> int:
    adapters = M.list_adapters()
    if not adapters:
        print("No adapters found.")
        return 1
    newest = adapters[0]
    print(f"adapter : {newest['name']}")
    print(f"loss    : {newest.get('final_loss')}")
    print(f"steps   : {newest.get('steps')}")
    print(f"batch   : {newest.get('batch_size')}  gc={newest.get('grad_checkpointing')}")
    print(f"books   : {newest.get('epochs')} epochs\n")

    spec = M.resolve_spec(newest["model_label"])
    desc = M.CHAT.load(spec, newest["path"])
    print(f"loaded  : {desc}\n")

    for q in QUESTIONS:
        print(f"Q: {q}")
        try:
            a = M.CHAT.reply(q, [], max_new_tokens=120)
        except Exception as exc:  # noqa: BLE001
            print(f"   ERROR: {exc}")
            return 1
        print(f"A: {a}\n")

    M.CHAT.unload()
    print("chat round trip OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
