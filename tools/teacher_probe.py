r"""
Find the right way to make the local teacher answer without endless reasoning.

Tries several switches and reports which one produces clean JSON.

Run:  .venv\Scripts\python.exe tools\teacher_probe.py
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distillstudio import library as L  # noqa: E402

PROMPT = """Read the passage and write 3 question-and-answer pairs about it.
Questions must be answerable only from the passage. Answers: complete sentences.
Reply with JSON only: {{"pairs": [{{"q": "...", "a": "..."}}]}}

Passage:
\"\"\"
{text}
\"\"\""""


def build_prompt(text: str) -> str:
    """Format safely - the prompt itself contains JSON braces."""
    return PROMPT.replace("{text}", text)


def try_variant(client, model, text, label, extra):
    print(f"--- {label} ---")
    kwargs = dict(
        model=model,
        messages=[{"role": "user", "content": build_prompt(text)}],
        temperature=0.7,
        max_tokens=1500,
    )
    kwargs.update(extra)
    t0 = time.perf_counter()
    try:
        resp = client.chat.completions.create(**kwargs)
    except Exception as exc:  # noqa: BLE001
        print(f"  ERROR: {type(exc).__name__}: {str(exc)[:180]}")
        return False

    msg = resp.choices[0].message
    content = (msg.content or "").strip()
    reasoning = getattr(msg, "reasoning_content", None) or ""
    elapsed = time.perf_counter() - t0
    print(
        f"  {elapsed:.1f}s | content={len(content)} reasoning={len(reasoning)} "
        f"finish={resp.choices[0].finish_reason}"
    )

    if not content:
        print("  -> empty content")
        return False

    body = content
    if "```" in body:
        body = body.split("```")[1]
        if body.startswith("json"):
            body = body[4:]
    s, e = body.find("{"), body.rfind("}")
    if s == -1 or e == -1:
        print(f"  -> no JSON. head: {content[:160]!r}")
        return False
    try:
        data = json.loads(body[s : e + 1])
    except json.JSONDecodeError as exc:
        print(f"  -> bad JSON: {exc}")
        return False
    pairs = data.get("pairs", [])
    print(f"  -> OK, {len(pairs)} pairs")
    for p in pairs[:2]:
        print(f"     Q: {p.get('q','')[:70]}")
    return len(pairs) > 0


def main() -> int:
    from openai import OpenAI

    client = OpenAI(base_url="http://127.0.0.1:1234/v1", api_key="local", timeout=600)
    model = client.models.list().data[0].id
    print(f"model: {model}\n")

    chunks = L.library_chunks()
    text = chunks[len(chunks) // 2]["text"][:1500]

    variants = [
        ("baseline", {}),
        ("no_think in prompt", {}),
        ("chat_template_kwargs", {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}),
        ("reasoning_effort none", {"extra_body": {"reasoning_effort": "none"}}),
    ]

    # Variant with /no_think appended to the content.
    print("--- /no_think suffix ---")
    kwargs = dict(
        model=model,
        messages=[{"role": "user", "content": build_prompt(text) + "\n/no_think"}],
        temperature=0.7,
        max_tokens=1500,
    )
    try:
        resp = client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        c = (msg.content or "").strip()
        r = getattr(msg, "reasoning_content", None) or ""
        print(f"  content={len(c)} reasoning={len(r)} finish={resp.choices[0].finish_reason}")
        print(f"  head: {c[:200]!r}")
    except Exception as exc:  # noqa: BLE001
        print(f"  ERROR: {str(exc)[:150]}")

    for label, extra in variants:
        if try_variant(client, model, text, label, extra):
            print(f"\nUSE THIS: {label}")
            return 0

    print("\nNo variant produced clean JSON.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
