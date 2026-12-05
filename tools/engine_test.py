r"""
End-to-end engine test: load a real model, probe VRAM, train briefly, chat.

Run:  .venv\Scripts\python.exe tools\engine_test.py [--tiny] [--model 1.5B]

Default is a short 1.5B run (~12 steps) to prove the whole path works.
Use --tiny to test the from-scratch model instead (fast, no download).
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distillstudio import library as L  # noqa: E402
from distillstudio import model as M  # noqa: E402


def main() -> int:
    tiny = "--tiny" in sys.argv
    label = "Tiny from scratch (~50M)" if tiny else "Qwen2.5-1.5B-Instruct"

    print("=" * 64)
    print(f" Engine test: {label}")
    print("=" * 64)

    info = M.require_cuda()
    print(f"GPU      : {info['name']} ({info['arch']}, bf16={info['bf16']})")
    print(f"VRAM     : {info['total_gb']:.1f} GB")

    spec = M.resolve_spec(label)
    print(f"Spec     : repo={spec.repo} qlora={spec.use_qlora}")
    print(f"Est VRAM : {M.estimate_footprint_gb(spec, spec.use_qlora):.1f} GB")

    chunks = L.library_chunks()
    if not chunks:
        print("Library is empty - downloading one book first.")
        L.download_gutenberg(11, "Alice's Adventures in Wonderland", "Lewis Carroll")
        chunks = L.library_chunks()
    print(f"Library  : {len(chunks)} chunks")

    t0 = time.perf_counter()
    job = M.TrainJob()
    job.start(spec, chunks[:40], epochs=1.0, lr=2e-4, use_compile=False, sample_every_s=25)

    last_msg = ""
    while job.running:
        st = job.state
        if st.message != last_msg:
            print(f"  [{st.elapsed:6.1f}s] {st.message}")
            last_msg = st.message
        if st.step:
            print(
                f"  step {st.step}/{st.total_steps} | loss {st.loss:.4f} | "
                f"batch {st.batch_size} | gc={st.grad_checkpointing} | "
                f"{st.tokens_per_sec:,.0f} tok/s | vram {M.vram_used_gb():.1f}GB"
            )
        time.sleep(2.5)

    st = job.state
    print()
    print(f"State    : failed={st.failed} finished={st.finished}")
    print(f"Message  : {st.message}")
    print(f"Steps    : {st.step} in {st.elapsed:.1f}s")
    print(f"Final loss: {st.loss:.4f}")
    print(f"Batch    : {st.batch_size} (gradual checkpointing={st.grad_checkpointing}, qlora={st.qlora})")
    print(f"Tok/s    : {st.tokens_per_sec:,.0f}")
    print(f"Peak VRAM: {M.vram_peak_gb():.1f} GB")
    if st.changes:
        print("Changes  :")
        for c in st.changes:
            print(f"  - {c}")
    if st.failed:
        print(st.error_trace)
        return 1
    print(f"Adapter  : {st.adapter_path}")

    if st.loss_history:
        first = st.loss_history[0]["loss"]
        last = st.loss_history[-1]["loss"]
        print(f"Loss     : {first:.4f} -> {last:.4f}")
    if st.sample:
        print(f"Sample   : {st.sample[:200]!r}")

    # --- chat with the trained adapter ------------------------------------
    print()
    print("--- Loading trained model for chat ---")
    adapter = st.adapter_path
    desc = M.CHAT.load(spec, adapter)
    print(f"Loaded   : {desc}")
    reply = M.CHAT.reply("What is this library about?", [], max_new_tokens=60)
    print(f"Reply    : {reply[:300]!r}")
    M.CHAT.unload()

    print()
    print(f"Total wall time: {time.perf_counter() - t0:.1f}s")
    print("ENGINE TEST PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
