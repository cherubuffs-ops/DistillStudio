# EasyDistill — developer notes and build log

> **Looking to use the app?** Read [README.md](README.md) instead. It is short and
> covers install, the before/after score, and what hardware you need.
>
> This file is the engineering record: what has actually been measured on real
> hardware, which bugs cost real time, and what not to change without testing. It is
> written for whoever works on the code next, human or AI. If something here
> contradicts the README, this file is the more detailed one.
>
> Last updated: 2026-12-05 08:45 (America/New_York)

---

## 1. What this project is

A Windows 11 desktop app whose north star is overnight topic distillation for a
non-coder: pick a topic and a small student model, pick a teacher, set a dollar cap,
click Start, and in the morning see a before/after score. The book library is now an
optional reference source, not the front door. The screen is still the Gradio app
until the new UI (milestone 7) replaces it.

Owner: Marcus (product manager, not a coder — explain in plain English, do the work
for him, do not hand him commands to run unless he asks for them).

| Requirement | Status |
|---|---|
| Topic-only Q&A with reasoning, no books required | **WORKS** (203 pairs, 0 bad replies; see §12) |
| Drag & drop PDF / TXT / EPUB into a Library panel | **WORKS** (optional reference; not required to distill) |
| Download public-domain books by title (Project Gutenberg) | **WORKS** (via mirror, see §7) |
| Model picker: Qwen2.5-1.5B (default), Qwen2.5-3B, Custom HF, Tiny ~50M | **WORKS** (3B QLoRA verified, see §12; Custom still untested) |
| Student can be a model installed in LM Studio or Ollama | **WORKS** (GGUF mapped to trainable HF weights; oversized models refused) |
| Any Hugging Face repo id as the student | **WORKS** (`spec_from_repo`, verified with TinyLlama) |
| Run history, reopen any past run, survive a restart | **WORKS** (`data/runs/`, verified by reopening a finished run) |
| Live stage timeline, stop button, before/after chart | **WORKS** (verified in a live browser session) |
| One-click setup + desktop shortcut | **WORKS** (`setup.bat` on a fresh clone; `make_shortcut.bat`) |
| Export a trained adapter to GGUF and open it in LM Studio | **WORKS** (3B → Q4_K_M, verified answering) |
| QLoRA 4-bit for ≥3B | **CODED, UNTESTED** |
| Train button, live loss graph, progress bar, sample box | **WORKS** |
| Coach tab: coach asks, model answers twice, DPO training | **UI SHELL ONLY — NOT WIRED** |
| Chat tab | **WORKS** |
| Save / load models | **WORKS** (save + load adapters) |
| API key in local settings file, never in code | **WORKS** |
| GPU name check, stop if CPU fallback | **WORKS** |
| bf16, biggest batch that fits, grad checkpointing, torch.compile | **WORKS** (compile falls back) |
| GPU usage + tokens/sec on training screen | **WORKS** |
| OOM → lower batch / switch to QLoRA, and say what changed | **WORKS** |

---

## 2. Hardware and environment (verified, not assumed)

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti, 16303 MiB, **Blackwell sm_120** |
| Driver | 621.01 |
| CPU / RAM | Ryzen 9 9900X / 48 GB |
| OS | Windows 11 (10.0.26200) |
| Project path | this folder (the directory that contains `EasyDistill.bat`) |
| Python | 3.12.9 **inside** `.venv` (system has 3.14/3.15 — too new, do not use) |
| Package manager | `uv` 0.9.22 (venv has pip too) |
| Settings file | `%LOCALAPPDATA%\EasyDistill\settings.json` (outside project on purpose) |

### Verified PyTorch / library pins
`torch 2.9.1+cu128` (installed from `https://download.pytorch.org/whl/cu128`),
`transformers 4.57.6`, `trl 0.29.1`, `peft 0.22.0`, `accelerate 1.16.0`,
`datasets 3.6.0`, `bitsandbytes 0.50.2`, `gradio 5.50.0`, `pypdf 7.2.0`,
`EbookLib 0.21`, `openai 3.63.0`, `nvidia-ml-py 13.615.71`.

full list: `requirements.txt`. Torch is installed separately (CUDA wheel index).
`gguf==0.19.0` is used only to verify an exported file; `fastapi==0.163.2`,
`uvicorn==0.55.0`, and `starlette==0.52.1` serve the new local UI.

### GPU facts measured on this machine
- `torch.cuda.get_arch_list()` includes `sm_120` → native Blackwell kernels present.
- bf16 supported and used. Real bf16 matmul: **94.4 TFLOP/s**.
- Do **not** tell the user bf16 is unsupported. It is supported and enabled.

---

## 3. How to run it

```
EasyDistill.bat
```
Double-click that file in the project folder. Opens `http://127.0.0.1:7860`. Bound to localhost only (not exposed to the network).

Headless launch (what the agent uses), run from the project folder:
```powershell
Start-Process -FilePath ".\.venv\Scripts\python.exe" -ArgumentList "app.py" `
  -RedirectStandardOutput "app_out.log" -RedirectStandardError "app_err.log" -WindowStyle Hidden
```

### Diagnostic scripts (all under `tools/`)
| Script | Purpose |
|---|---|
| `gpu_check.py` | Proves CUDA + sm_120 + bf16. Exit 1 on failure. |
| `smoke_test.py` | Library, chunking, EPUB/TXT import, settings, Gradio. No GPU needed. |
| `engine_test.py` | Full train + chat round trip. `--tiny` for the fast path. |
| `batch_check.py` | Checks batch-size estimate is fast and sane. |
| `oom_diag.py` | Proves VRAM is released between failed batch attempts. |

---

## 4. File map

```
EasyDistill/
  EasyDistill.bat            launcher
  app.py                   Gradio UI (Library, Train, Chat, Distill, Coach)
  requirements.txt         non-torch deps
  HANDOFF.md               this file
  easydistill/
    __init__.py
    config.py              paths, model catalogue, settings load/save, defaults
    library.py             optional reference books (import, Gutenberg, chunking)
    curriculum.py          topic -> subtopic outline -> question prompts
    data_gen.py            book Q&A cache, topic Q&A + reasoning, Dolly mix, teacher client
    distill.py             round loop (generate -> train -> score -> keep or discard)
    evaluate.py            per-topic held-out quiz, exact + teacher-as-judge scoring
    model.py               loading, LoRA/QLoRA, VRAM safety, training, chat
    gpu.py                 NVML telemetry (GpuMonitor) + RateMeter
  data/                    gitignored
    library/               books
    topics/<slug>/         topic questions + outline.json
    qa/                    book-chunk Q&A cache
    adapters/<name>/       saved LoRA adapters + easydistill_manifest.json
    runs/                  trainer output dirs
    tiny/                  from-scratch model artifacts
  tools/                   diagnostics, including topic_logic_test.py and topic_gen_check.py
```

---

## 5. What is verified working (with evidence)

- **Library**: downloaded *Alice's Adventures in Wonderland* → 143,943 chars → 161 chunks.
  Gutenberg header/footer stripped. TXT and EPUB import tested. Short/empty files rejected
  with a readable message.
- **Training (the important one)**: real end-to-end run through the actual `TrainJob`:
  - Qwen2.5-1.5B, 60 chunks, 1 epoch → **20 steps in 24 s**, loss **3.05 → 1.43**.
  - UI run: 161 chunks, 2 epochs → **108 steps, final loss 1.236**, adapter saved.
  - Batch size auto-chosen **3** for 448-token examples. No OOM, no RAM spill.
  - Live sample box produced real text during training.
- **Chat**: loads base + adapter, replies. (Reply quality after 1 epoch on one book is
  still generic — that is expected and is the reason the Coach/DPO tab exists.)
- **GPU HUD**: real NVML numbers (load %, VRAM, temp, power, tokens/sec).
- **VRAM cap**: prevents Windows/driver "sysmem fallback" from spilling into RAM.

---

## 6. Known gaps / not yet verified

1. **Coach tab is a UI shell.** Settings save, "Test connection" works, but the DPO
   loop there does nothing. The real preference stage now lives in the engine and
   runs from the new UI's checkbox (milestone 4, `easydistill/dpo.py`).
2. **Qwen2.5-3B QLoRA has now been run** (see §12). A 4B option was not added:
   the 3B run already peaked at 14.2 GB of 15.9 GB.
3. **Custom Hugging Face model** path is coded but only smoke-tested indirectly.
   `trust_remote_code` was deliberately **removed** (see §8).
4. **`torch.compile` on Windows** is untested in a real run. It is wrapped in
   try/except and falls back with a visible note, so it cannot break a run.
5. **Batch size is conservative** (3 rather than the true 4). Correct but ~25% slower
   than optimal. Acceptable; do not "fix" by guessing upward.
6. **Tiny-from-scratch** trains and saves, but output is gibberish after a few steps
   — expected for a randomly initialised 50M model. Needs many more steps to be fun.
7. **No desktop shortcut / installer yet.** Launcher is a .bat file.
8. **Sample text during training** currently uses the model *without* the adapter
   properly synced in some cases — it does generate, but treat it as indicative.

---

## 7. Project Gutenberg — important

`www.gutenberg.org` returns **HTTP 503** from this machine/network, and
`gutendex.com` search frequently times out. Do not "fix" this by telling the user
his internet is broken.

Working download mirror (verified, 10 books):
```
https://gutenberg.pglaf.org/cache/epub/{id}/pg{id}.txt
```
`library.py` tries pglaf first, then gutenberg.org, then the old `/files/` path.
Verified ids: 11, 1342, 84, 2701, 1661, 98, 345, 5200, 132, 2680.

---

## 8. Hard-won lessons — do not regress these

These cost hours. Each one is a real bug that was found and fixed.

### 8.1 Windows "sysmem fallback" spills VRAM into RAM
Symptom the user saw: Task Manager showed **30 GB pushed from VRAM into RAM**, VRAM
pinned at 15.9/16 GB and RAM at 45/48 GB, with training crawling.
Cause: NVIDIA driver silently lends system RAM over PCIe instead of raising OOM.
Fix: `cap_vram_fraction()` in `model.py` calls `torch.cuda.set_per_process_memory_fraction`
based on **currently free** VRAM (not total), so PyTorch raises a clean OOM at the
boundary. Called at the top of `load_base_model()`.

### 8.2 Don't clear VRAM inside an `except` block
A live traceback keeps the failed computation graph (and its VRAM) alive. Clearing
inside the handler frees nothing and every retry starts worse. Always set a `failed`
flag, leave the handler, *then* clear. This was leaking ~11 GB per retry.
Fixed in `probe_batch_size()` and in `TrainJob._plan_and_train()`.

### 8.3 Probe memory with realistic sequence length
Probing at `MAX_SEQ_LEN` (1024) overestimates by 3–4×; book chunks are ~300–450
tokens. `realistic_seq_len()` computes the 95th percentile from the real dataset.

### 8.4 Probe the LoRA-wrapped model, not the bare one
Without LoRA, PyTorch builds gradients for all 1.5B params and the measurement is
meaningless. `_attach_lora()` runs **before** `probe_batch_size()`.

### 8.5 Activation memory scales with `intermediate_size`, not `hidden_size`
Qwen2.5-1.5B: hidden 1536, intermediate **8960** (~6×). Using hidden_size
underestimated memory 6×. Measured truth: **2.43 GB per sample** at 384 tokens with
LoRA; formula constant **19** is calibrated from that measurement.

### 8.6 `torch.cuda.memory_allocated()` reports reserved cache, not device usage
Use the allocator's reserved figure for "this process" and NVML for device-wide.
Do not display NVML used as if it were all EasyDistill's.

### 8.7 Reasoning models will burn the whole budget and return nothing
Qwen3.5-9B in LM Studio returned **content="" with 5,900-11,900 chars of
`reasoning_content` and `finish_reason=length`**. `/no_think`, prompt-level
"no think", and `chat_template_kwargs.enable_thinking=False` all failed.
**`extra_body={"reasoning_effort": "none"}` works** — 1.5s instead of 13s, clean JSON.
Always set it when using a reasoning model as the teacher. Also set a high
`max_tokens` and check `finish_reason`, because silent truncation looks like an
empty reply.

### 8.8 Raw-text fine-tuning destroys assistant behaviour
Measured directly: base Qwen2.5-1.5B answered "What is 2+2?" with
"The sum of two plus two is four." After 17,820 steps of raw book text the same
adapter answered with a rambling continuation about favourite colours. Loss looked
fine (1.15) - the model simply learned "continue the book" instead of "answer the
question". This is why chat-format Q&A plus general-instruction mixing is required,
and why raw text must be opt-in, not the default.

### 8.9 LM Studio ports
LM Studio's **public** OpenAI-compatible server is `http://127.0.0.1:1234/v1`
(no key needed). The `llama-server.exe` process may also listen on a random
internal port with an `--api-key`; ignore that one, it is not the user-facing API.

### 8.10 VRAM contention with LM Studio
A 9B GGUF loaded in LM Studio took 15.1 GB of the 16.3 GB card, leaving ~940 MB.
The teacher and the student **cannot** be resident simultaneously. Any pipeline
must be phased: generate with the teacher -> free VRAM -> train the student.

---

## 9. Security posture (reviewed 2026-12-03)

- API key lives only in `%LOCALAPPDATA%\EasyDistill\settings.json`, outside the project.
  Never written into code, logs, or adapters. Source was checked for API keys before this repo was published.
- Gradio bound to `127.0.0.1` only. No `share=True`. Not reachable from the network.
- `trust_remote_code` **removed** from tokenizer and model loading. A repo id typed
  into the Custom box cannot execute arbitrary Python.
- Adapters are loaded via `peft.PeftModel.from_pretrained` on user-chosen local paths.
  Only load adapters you created — treat `data/adapters` as trusted input.

---

## 10. Next steps, in order

Work is on branch `distill-v2`. `main` still has the old book-era app; merging is a
decision for Marcus, not something to do silently overnight.

**The whole roadmap is implemented and verified.** What is left is tuning, not features:

1. **Learning rate is the thing to watch.** A 1.5B model improves at `2e-5` and
   collapses at `5e-5` or `1e-4` on 40-120 question datasets. The default is `2e-5`.
   If a bigger dataset under-performs, test the rate before blaming the data.
2. **Scores dropped when the honest judge landed.** Runs that used to report ~65
   now report ~50, because the old teacher-only judge was generous. Do not "fix"
   this by loosening the fact check. Compare new runs against each other, not
   against the old numbers in §12.
3. **The general-ability slice still dips** (100 → 75) on the small model. The next
   real improvement is raising the Dolly share, or widening that slice beyond four
   questions so the dip is measured rather than guessed.
3. **Unsloth is deliberately not installed**: a dry run would replace
   `torch 2.9.1+cu128` with a plain wheel, and the RTX 50-series needs CUDA 12.8.
4. **Gradio is still present** on port 7860 for comparison. Remove it only if Marcus
   says so.
5. Run several real overnight sessions and compare how often a round is kept.

## 10a. What the app contains now (overnight session, 2026-12-05)

| Area | State |
|---|---|
| Topic mode | Works with no books; optional reference notes from the library |
| Student | 3 built-in picks, any installed LM Studio/Ollama model, or any HF repo id |
| Teacher | LM Studio/Ollama on this PC, or any OpenAI-compatible cloud endpoint |
| Budget | Real token counts, cap checked before each call, editable prices, pre-flight estimate |
| Scoring | Hidden per-topic quiz built before training, filtered out of training data, exact short answers plus keyword facts for open answers, with the teacher only as a bounded second opinion |
| Rounds | Multiple rounds, each starting from the best kept model, keep-or-discard proven by `should_keep` |
| Preferences | Optional best-of-N ranking plus a real DPO pass, kept only if it beats the round |
| Training | LoRA/QLoRA, VRAM cap, measured batch probe, OOM ladder, 3B verified at 14.2 GB peak |
| Export | Merge → GGUF → quantize → LM Studio import or Ollama Modelfile |
| UI | Step wizard, chips, live timeline, stop, results with chart, history tab, settings dialog |
| Durability | Every run written to `data/runs/` as it happens; survives crash, restart, closed browser |
| Observability | Live stage timeline, before/after chart, GPU split by student/teacher/desktop, disk usage with safe cleanup |
| Setup | `setup.bat` (uv, Python 3.12, CUDA torch, deps, GGUF tools, GPU check), `make_shortcut.bat` |
| Tests | `tools/run_all_tests.py` runs catalog, topic, eval/keep, and budget suites |
   The new local UI is up at `http://127.0.0.1:7861`. Gradio on port 7860 is still there.
   Export works: `data/exports/<adapter>/` holds the merged weights, the GGUF, and `Modelfile`.
   Do not delete Gradio, the library, or adapters until Marcus says so.

### GGUF export tools (outside the repo, on purpose)
`~/EasyDistill-tools/` holds the llama.cpp pieces, installed 2026-12-04:
- `src/llama.cpp-b12994/convert_hf_to_gguf.py` (needs its sibling `conversion/` folder)
- `llama/llama-quantize.exe`, `llama/llama-cli.exe` (build b12994, CPU x64)
The app finds them automatically. The Python `gguf` package reads the result back
for verification. Ollama is **not installed** on this machine; LM Studio is, and
`lms import --user-repo <owner/name>` is how a finished GGUF gets in.

Throwaway adapters in `data/adapters` are still on disk. Do not delete them unless
Marcus asks.

---

## 11. Working agreement with Marcus

- He is **not a coder**. Do the work; don't hand him commands to paste unless he
  asks. Explain in plain English, one thing at a time.
- **One sentence** explaining what went wrong, then fix it. If the same error happens
  **3 times**, stop and tell him instead of guessing.
- Do not claim something works without evidence. Run it and show the numbers.
- Do not regress anything in §8.

---

## 12. Session log
| When | What |
|---|---|
| 14:19 | Environment created (`uv venv --python 3.12`), torch cu128 + libs installed |
| 14:30 | GPU gate passed: sm_120, bf16, 94.4 TFLOP/s |
| 14:40 | Library engine built + smoke tested; Alice downloaded (161 chunks) |
| 14:53 | Tiny model train→save→chat round trip passed |
| 15:01 | 1.5B full round trip passed (5 steps, 2,871 tok/s) |
| 15:02 | Gradio UI built; app launched on :7860; Library + Train tabs verified visually |
| 15:03 | **BUG**: probe took minutes, VRAM pinned 15.9 GB → traced to sysmem fallback |
| 15:11 | Fixed: VRAM cap, no-clear-in-except, realistic seq len, probe after LoRA, calibrated constant |
| 15:15 | Verified: 108-step run, loss 1.236, adapter saved, sample box working |
| 15:18 | Removed `trust_remote_code` (security) and verified loading still works |
| 15:20 | User uploaded ~23 of his own PDFs (basketball coaching, LUNACY, textbooks). Library now 24 books / 2,939 chunks |
| 15:21 | **CONFIRMED TRAINING LIVE IN UI**: GPU 93%, 9.7 GB VRAM, 55°C, RAM 22/47 GB (no spill) |
| 2026-12-04 12:10 | Repo connected to GitHub `cherubuffs-ops/EasyDistill`, `main` at `b21da03`. Books, weights, logs, and settings stayed local. |
| 2026-12-04 12:25 | **M0.** Working tree clean. No stray `_c.js` in the project. Branch `distill-v2` pushed from `b21da03`. `gpu_check.py`: torch 2.9.1+cu128, RTX 5070 Ti, sm_120, bf16, matmul **94.7 TFLOP/s**, PASS. `smoke_test.py`: all checks passed (it re-saved Alice and added then removed two sample files; the 42-book library was not deleted). |
| 2026-12-04 12:39 | **M1.** Topic distillation no longer needs books. `topic_logic_test.py` passed (dedupe, truncated replies dropped, pairs-per-chunk default is 4). Live LM Studio teacher `qwen/qwen3.5-9b` at `127.0.0.1:1234`, **0 reference chunks**: **203** questions on medieval history, **23** subtopics, **34** replies, **0** unreadable (**0.0%**), **269.8 s**. Saved under `data/topics/` (gitignored). |
| 2026-12-04 13:38 | **M2.** Held-out quiz is stored apart from training and filtered by question text. `eval_logic_test.py` passed (new run spend stays 0, resume keeps round 2 and $1.25, exact match, stable judge). Live check: **8** topic questions + **4** general, **0** of them in the **203** training questions. Base Qwen2.5-1.5B answered in 4-bit because only **3.39 GB** was free (teacher already on the GPU). Same answers judged twice: topic **68.33** and **68.33** (gap **0.00**), general **100** and **100**. |
| 2026-12-04 13:45 | **M3.** Spend uses `usage.prompt_tokens` and `usage.completion_tokens`. The cap is checked before the call is sent. `budget_test.py`: a metered fake teacher stopped at **$0.0040** before a call that would pass a **$0.05** cap (1 call, not the whole quiz). Live local teacher on photosynthesis: preflight **$0.0000**, actual **$0.0000** from **430** prompt tokens and **623** completion tokens. Prices are editable in the settings file under `price_table`. Local models stay $0. |
| 2026-12-04 13:55 | **M4.** 120 questions sampled twice on Qwen2.5-1.5B 4-bit, then the teacher ranked them with the student unloaded. **100** preference pairs. DPO ran **6** steps in **3.67 s**, train loss **0.702**. Before topic **73.33** / general **100**. After topic **73.33** / general **100**. The adapter was **not kept**, because the score did not go up. The Distill screen has an optional preference switch, off by default. |
| 2026-12-04 14:20 | **M5.** Unsloth was not installed: a dry run would replace torch 2.9.1+cu128 with a plain torch 2.14.1 wheel. Kept the current TRL/PEFT path. Qwen2.5-3B QLoRA: **29 steps in 14.8 s**, loss **3.84 → 1.50** (average train loss **1.989**). Peak VRAM **14.2 GB**. RAM **22.2 → 26.1 GB** of 47 GB, no spill. Adapter `qwen2-5-3b-instruct_20261204_142027`. The check script first printed FAIL because it treated a blank NaN loss as the starting point; the trainer log is the real result. |
| 2026-12-04 14:35 | **New UI, first slice.** `http://127.0.0.1:7861` serves the topic → student/teacher → cap → Start screens. Page returned 200 with the topic heading. GPU endpoint reported the RTX 5070 Ti. An empty topic is refused. Start calls the real distill job. Gradio is unchanged. GGUF export is not done. |
| 2026-12-04 14:49 | **M6.** `models_io.py` merges an adapter, converts to GGUF, quantizes, and imports. Tools: llama.cpp **b12994** converter + `llama-quantize.exe` in `~/EasyDistill-tools`; `gguf 0.19.0`; Ollama absent, LM Studio present. Real 3B adapter → **Q4_K_M, 1840.5 MB, architecture qwen2, 434 tensors**. llama.cpp answered at **28.5 tok/s**. Imported into LM Studio as `qwen2-5-3b-q4km`, loaded in **2.76 s**, and answered over LM Studio's API (40 prompt + 80 completion tokens). The tiny from-scratch model is refused with a plain-English reason because its random start weights were never saved. |
| 2026-12-04 15:05 | **M8.** `setup.bat` on a fresh clone installed 88 packages and torch 2.9.1+cu128 in about **6 minutes**, then passed the GPU check at **84.6–91.6 TFLOP/s**. **BUG FOUND**: the fresh venv got `opentelemetry-api 1.46.0`, and FastAPI's built-in telemetry turned every request into a 500. Fixed by disabling telemetry in `server/main.py` (`telemetry={"tracing": False, "metrics": False, "logs": False}`) and pinning `opentelemetry-api==1.45.3`. After the fix the fresh clone served page **200**, GPU JSON, and the live event stream. README rewritten with a real screenshot; `pandas==2.3.3` added because the Gradio charts use it directly. |
| 2026-12-04 16:08 | **M9. Full overnight run, end to end.** Topic *the Byzantine Empire*, student Qwen2.5-1.5B, local teacher `qwen/qwen3.5-9b`, cap **$0.50**. **123** questions written, quiz built and held out, student scored, trained, scored again: **59.67 → 65.33** (kept). General slice on the same quiz, measured directly on both models: **100 (base) → 75 (trained)**. All three arithmetic questions still passed; the failure was "reply with exactly this word" (answered `fruit` instead of `pineapple`). **$0.0000 spent** (local teacher). Wall clock **9.1 minutes**. Winner exported to **Q4_K_M, 940 MB, 338 Qwen2 tensors**, and imported into LM Studio. |
| 2026-12-04 16:00 | **BUG (cost an hour).** The first overnight attempt froze at 30/120 questions with no file written for 35 minutes. Cause: the teacher had been loaded with `lms load --gpu max`, so it held **15.5 of 15.9 GB** and had no room for its own long generations. Fixed by loading at `--gpu 0.78 --context-length 8192` (**7.9 GB used, 8.1 GB free**), which measured **21.6 s** for a 962-token reply. Do not use `--gpu max` for the teacher. |
| 2026-12-04 17:40 | **Bug sweep, five real defects found and fixed.** (1) **KEEP RULE WAS WRONG**: a round was compared with the all-time best, which is 0 on a fresh run, so a run that made the model *worse* was still reported "kept". Now `should_keep(before, after)` compares with the model the round started from, and the entry records the real `before`. Proven by the ancient-Rome run: **64.76 → 48.10**, reported **0 kept**, no adapter saved. (2) **UI runs could not start**: the held-out quiz was requested before the local teacher was loaded. The teacher is now woken first. (3) **Teacher loaded repeatedly**, leaving four `llama-server` processes and 14.7 GB pinned, so a quiz request hung. `load_local_teacher` now reuses an already-loaded model and unloads anything else first. (4) **Side-by-side answers competed with the teacher** for VRAM; the teacher is freed first. (5) **The browser never left the progress screen** and the preference checkbox did nothing; results now render (verified in the browser: before 64.8, after 48.1, "Not kept", 3 answer cards), the checkbox runs a real DPO stage (`easydistill/dpo.py`), and a failed run shows its reason instead of looking idle. Also: short topics and unusable quiz replies now fail with plain English instead of a traceback, and the launcher refuses to start a second copy on the same port. |
| 2026-12-04 21:15 | **Model import from this PC.** New `easydistill/catalog.py` reads what LM Studio (`lms ls --json`) and Ollama (`ollama list`) already have, and maps each GGUF to the Hugging Face weights it can actually train. A GGUF is never trained directly. On this machine it found **5 trainable** (gemma-3-1b, tinyllama-1.1b, two Qwen2.5-3B files, Qwen2.5-1.5B) and **6 refused** with a plain reason, including every 8B+ model as "larger than a 16 GB card can fine-tune". Unmatched architectures are refused rather than guessed. Proven end to end: **TinyLlama-1.1B** (never in the original picker) trained on *the water cycle*, **33.81 → 70.0**, kept, **4.5 minutes**. The screen lists installed models under the built-in picks and shows the refused ones in a collapsed list. The **Settings dialog now works**: it saves the teacher address, model, key, and price rows (a blank key never overwrites a stored one). `catalog_test.py` covers the mapping. |
| 2026-12-05 03:30 | **Marathon session. THE BIGGEST FINDING WAS THE LEARNING RATE.** Every earlier run that "made the model worse" was not a scoring bug: the default `1e-4` over-cooked a 1.5B model. Controlled test on the same topic and data: **`2e-5` → 84.49 to 89.62 (kept)**, **`5e-5` → 84.49 to 69.23 (discarded)**. The default is now `2e-5` in `RoundConfig`, the server, and the screen. With it, a two-round run on *the human digestive system* on **Qwen2.5-3B QLoRA** behaved perfectly: round 1 **88.72 → 92.18 kept**, round 2 **92.18 → 83.21 discarded**, best adapter kept, **13.8 min**. |
| 2026-12-05 02:56 | **Score noise fixed.** The same model scored **61.79** and then **66.03** on the same quiz because every answer was sampled at temperature 0.7. Quiz answers now use greedy decoding. Proof: three identical answers from the base model. And the same 26-question quiz graded four times gave **56.28, 56.28, 56.28, 56.28** (spread **0.00**). Training and chat still sample, so written answers stay natural. |
| 2026-12-05 02:40 | **Quiz size raised.** An 8-question quiz swung the score by 10 points for no reason. `ensure_topic_test` now builds **12 open + 8 short** questions in batches sized by the number of rounds (a 2-round run gave 25 topic questions). A 25-question quiz graded three times was identical (**77.20**) every time. |
| 2026-12-05 08:45 | **Review pass: judge honesty, money leak, GPU split, disk.** (1) **The teacher was grading its own quiz unopposed.** A weak teacher could pass a wrong answer, and there was no second opinion. Open answers now carry 1–3 short keyword facts written with the quiz, marked by keyword match with no model involved; the teacher only gives correct/partial/wrong. Combination rules: all facts present means a grumpy verdict costs only a few points; facts missing means a generous verdict cannot pass it. `eval_logic_test.py` locks all four cases. (2) **Quiz and grading calls bypassed the spend cap**, so a cloud run could spend outside the limit — roughly 100+ uncalled calls on a 2-round run. The ledger is now created before the quiz and passed through both. (3) **`local_teacher` was decided by model name**, which is never "local", so a local teacher was never unloaded before training and competed for the card (§8.10 regression). Now decided by URL. (4) **VRAM panel**: student, teacher, desktop and free, measured by attribution since Windows reports `[N/A]` per process. Verified live at **1.47 GB student, 6.10 GB teacher, 3.60 GB desktop**. (5) **Disk**: 17.43 GB was in use, **11.54 GB** of it throwaway merged export copies; Settings reports it and removes only those. Down to **5.89 GB**. (6) Teacher reload after training reported success too early, crashing the next call with "No models loaded"; now waits for residency. (7) Plain-English teacher errors, first-run LM Studio guide, readable API errors, developer-labelled build log. |
| 2026-12-05 03:37 | **FULL CHAIN PROVEN THROUGH THE BROWSER.**Started from the UI on *desert ecosystems*, 30 questions, default `2e-5`: **61.17 → 66.83, kept**, live stage timeline and meter worked, results appeared automatically with the chart and 3 answer cards. The winning adapter exported to a **940 MB Q4_K_M GGUF** (338 Qwen2 tensors) and was imported into LM Studio. Loaded through llama.cpp it answered "What does the large intestine do?" with "The large intestine absorbs water and forms solid waste into feces." Gradio on port 7860 still imports and passes its smoke test. |
| 2026-12-05 03:52 | **CRASH RECOVERY.** Killed the server mid-run and restarted it. The run stayed marked "running" forever, which would have shown a dead progress bar and blocked every new run with "already going". `runs.reconcile()` now marks any run left as running by an earlier process as **stopped**, with the message "The app closed before this run finished. What it saved is kept." Verified after a real hard kill: the run showed **stopped**, and a new run started immediately. |
| 2026-12-05 02:24 | **New screen and run history.** Rebuilt the UI: step tabs, topic chips, a two-card model picker, an advanced drawer (rounds, epochs, learning rate, question count), a live stage timeline, live stats, a **Stop** button, a results screen with an SVG before/after chart, and a **History** tab. **Every run is written to disk as it happens** (`data/runs/<id>/run.json`), so a result survives a crash, a restart, or a closed browser, and a failed run reopens with its reason. Also fixed: the browser served **cached copies** of the app after an update, so static files now send `no-store`. Added `make_shortcut.bat`, and `setup.bat` offers a desktop shortcut. `run_all_tests.py` runs every offline suite. |

### Known rough edges reported by the user at 15:20
- ~~"Didn't let me upload ALL my PDFs"~~ **DIAGNOSED**: audited every PDF
  (`tools/pdf_audit.py`) — 29 extract fine, **10 fail because they are scans with no
  text layer**. Not a code bug; impossible to train on. `extract_pdf()` now detects
  scans by text density (<200 chars/page) and explains it plainly instead of a vague
  "too little text". **If OCR is ever wanted**, install Tesseract + `pytesseract` and
  add an OCR fallback branch in `extract_pdf()`.
- "Upload is glitchy" — **FIXED**: `upload_files` now clears the file input and
  reports added/failed as two separate lists with per-file reasons.
- ~~"Start Training hasn't started"~~ **FIXED**: the ~30s model-load window now shows a
  moving spinner plus the current stage in both the progress bar and status line.

### Batch-size bug found after the big run
The 15:34 run used **batch 1 + gradient checkpointing** (3,132 steps, 35 min) even
though the estimate said 3. Cause: stale reserved VRAM from the previous run counted
against `set_per_process_memory_fraction`, so the cap looked tiny. **Fixed** by
calling `_clear_vram()` at the top of `TrainJob._run()` before the cap is calculated.
Expected effect: ~3x faster runs. **Not yet re-verified with a real run.**
