"""
Check the My Models rules without training anything.

Run:  .venv\\Scripts\\python.exe tools\\my_models_test.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distillstudio import my_models  # noqa: E402

PASS, FAIL = "[ok]", "[FAIL]"
failures = 0


def check(label: str, condition: bool, detail: str = "") -> None:
    global failures
    if condition:
        print(f"{PASS} {label}" + (f"  ({detail})" if detail else ""))
    else:
        failures += 1
        print(f"{FAIL} {label}" + (f"  ({detail})" if detail else ""))


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        my_models.MODELS_DIR = Path(td)

        print("=== Names are versioned, never reused ===")
        name1, v1 = my_models.next_name("Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B-Instruct", "volcano types")
        check("first name", name1 == "qwen15b-volcano-types-v1", name1)
        (Path(td) / name1).mkdir()
        name2, v2 = my_models.next_name("Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B-Instruct", "volcano types")
        check("second name bumps the version", name2 == "qwen15b-volcano-types-v2", name2)
        check("version numbers increase", v2 == 2, str(v2))

        print("\n=== A saved model carries its topics ===")
        adapter = Path(td) / "fake_adapter"
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
        card = my_models.save_from_run(
            str(adapter), "Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B-Instruct",
            "volcano types", 40.0, 52.0, 75.0, "run-1",
        )
        check("card created", card is not None)
        check("topic recorded", card.topics[0]["topic"] == "volcano types")
        check("scores recorded", card.topics[0]["before"] == 40.0 and card.topics[0]["after"] == 52.0)
        check("adapter copied", card.adapter_path.exists())

        print("\n=== A child model keeps the parent's topics ===")
        child = my_models.clone_for_topic(card, "earthquake causes")
        check("child has a parent", child.parent == card.name, child.parent)
        check("child inherits the old topic", [t["topic"] for t in child.topics] == ["volcano types"])
        my_models.add_topic(child, "earthquake causes", 45.0, 55.0, 70.0, "run-2")
        check(
            "child has both topics",
            sorted(t["topic"] for t in child.topics) == ["earthquake causes", "volcano types"],
        )
        check("version bumped", child.version > card.version, str(child.version))

        print("\n=== A big drop on an old topic is refused ===")
        ok = my_models.regression_against(child, {"volcano types": 50.0})
        check("small drop is allowed", ok == [], str(ok))
        bad = my_models.regression_against(child, {"volcano types": 30.0})
        check("big drop is caught", len(bad) == 1, str(bad))

        print("\n=== Replay uses the earlier topics ===")
        check("replay lists the other topic", my_models.replay_topics(child, "earthquake causes") == ["volcano types"])

        print("\n=== Family tree nests the child ===")
        tree = my_models.family_tree()
        names = [row["name"] for row in tree]
        check("both models listed", len(names) >= 2, str(names))
        check("child is indented under the parent", any(row["depth"] == 1 for row in tree))

    print()
    if failures:
        print(f"{failures} check(s) failed.")
    else:
        print("All checks passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
