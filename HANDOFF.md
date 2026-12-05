# DistillStudio — engineering notes

> **Using the app?** Read [README.md](README.md) instead. It covers install, the
> before/after score, and hardware.
>
> This file is for whoever works on the code next. It records what was measured on
> real hardware, the bugs that cost the most time, and the things that must not be
> changed without testing them again.
>
> Last updated: 2026-12-05 (America/New_York)

---

## 1. What this is

A Windows desktop app for overnight topic distillation. You name a topic, pick a
small student model and a teacher, set a dollar cap, and press Start. Overnight the
teacher writes a curriculum and a held-out quiz, the student is scored, trained, and
scored again, and in the morning you get a before/after score plus the answers side
by side.

The app is a FastAPI server (`server/`) with a plain HTML/JS front end (`web/`),
reached at `http://127.0.0.1:7861`. An older Gradio interface (`app.py`, port 7860)
remains in the repo for reference but is not maintained.

| Area | State |
|---|---|
| Topic-only question generation, no books required | Works |
| Questions with step-by-step reasoning | Works |
| Source-backed answer keys (Wikipedia, extra wikis, own notes) | Works |
| Computed maths keys via sympy | Works |
| Held-out quiz, filtered out of training data | Works |
| Fact-and-verdict grading with bounds | Works |
| Verified / unverified score split | Works |
| Multi-round training, keep only if better | Works |
| General-ability guard (12 exact questions) | Works |
| Optional preference rounds (DPO) | Works |
| LoRA / QLoRA on 1.5B–3B | Works |
| Save a model and continue it on a new topic (My Models) | Works |
| Export to GGUF, import to LM Studio / Ollama | Works |
| Live stage timeline, stop, history, GPU split | Works |
| One-click `setup.bat` and a `.bat` launcher | Works |

---

## 2. Hardware and environment

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti, 16303 MiB, Blackwell **sm_120** |
| Driver | 621.01 |
| CPU / RAM | Ryzen 9 9900X / 48 GB |
| OS | Windows 11 (10.0.26200) |
| Python | 3.12.9 inside `.venv` (system 3.14/3.15 is too new) |
| Package manager | `uv` |
| Settings file | `%LOCALAPPDATA%\DistillStudio\settings.json`, outside the project |

Verified pins: `torch 2.9.1+cu128` (from the PyTorch CUDA 12.8 index),
`transformers 4.57.6`, `trl 0.29.1`, `peft 0.22.0`, `accelerate 1.16.0`,
`datasets 3.6.0`, `bitsandbytes 0.50.2`, `gradio 5.50.0`, `gguf 0.19.0`,
`fastapi 0.163.2`, `uvicorn 0.55.0`, `starlette 0.52.1`, `pandas 2.3.3`.
Torch is installed separately from `requirements.txt` because of the CUDA index.

Measured on this machine: `sm_120` kernels present, bf16 supported, a real bf16
matmul at **94.7 TFLOP/s**, and Qwen2.5-3B QLoRA peaking at **14.2 GB** of 15.9 GB.

---

## 3. Layout

```
DistillStudio/
  Start-DistillStudio.bat   launcher: starts the server, opens the browser
  setup.bat                 one-click install
  make_shortcut.bat         desktop shortcut only
  app.py                    old Gradio screen (port 7860, unmaintained)
  server/main.py            FastAPI: JSON API, SSE, readable errors
  web/                      index.html, app.js, style.css
  distillstudio/
    config.py     paths, model catalogue, settings
    pricing.py    official API price table (one source for code and settings)
    budget.py     token spend, cap enforcement, price matching
    library.py    optional reference books
    curriculum.py topic -> subtopic outline -> question prompts
    data_gen.py   teacher client, topic Q&A, Dolly mix
    sources.py    Wikipedia / wikis / notes, sympy maths, evidence checks
    evaluate.py   held-out quiz, grading, verified split, review helpers
    distill.py    round loop, review pause, GPU phasing, honest headline
    preferences.py, dpo.py   preference stage
    my_models.py  saved models, cards, replay, regression guard
    models_io.py  merge, GGUF, quantize, LM Studio / Ollama
    runs.py       durable run records, crash reconciliation
    gpu.py        NVML telemetry, student/teacher VRAM split
    catalog.py    installed models -> trainable HF weights
  data/                      gitignored: books, topics, adapters, runs, models,
                             exports, caches
  tools/                     diagnostics and tests
```

### Running the tests

```
.venv\Scripts\python.exe tools\run_all_tests.py
```

It runs ten offline suites and prints a final pass or fail count:

| Suite | Script |
|---|---|
| catalog mapping | `tools/catalog_test.py` |
| topic generation | `tools/topic_logic_test.py` |
| eval and keep rule | `tools/eval_logic_test.py` |
| spend cap | `tools/budget_test.py` |
| my models | `tools/my_models_test.py` |
| teacher context | `tools/context_check.py` |
| video memory attribution | `tools/vram_attribution_check.py` |
| live progress | `tools/progress_check.py` |
| exact answer marking | `tools/exact_match_check.py` |
| run isolation and stop | `tools/run_isolation_check.py` |

The list lives in `tools/run_all_tests.py`; if you add a suite there, add it here too.
Everything else in `tools/` is a live diagnostic: `gpu_check.py`, `smoke_test.py`,
`engine_test.py`, `overnight_check.py`, `export_check.py`, and the `*_check.py`
scripts that hit a real teacher.

---

## 4. Hard-won lessons — do not regress these

Each of these was a real bug, found the hard way.

### 4.1 Windows "sysmem fallback" spills VRAM into RAM
Task Manager showed 30 GB pushed from VRAM into RAM, VRAM pinned at 15.9/16 GB, RAM
at 45/48 GB, training crawling. The NVIDIA driver silently lends system RAM over
PCIe instead of raising OOM. `cap_vram_fraction()` calls
`torch.cuda.set_per_process_memory_fraction` based on **currently free** VRAM, so
PyTorch raises a clean OOM at the boundary instead. Called at the top of
`load_base_model()`.

### 4.2 Never clear VRAM inside an `except` block
A live traceback keeps the failed graph alive, so clearing inside the handler frees
nothing and every retry starts worse. Set a `failed` flag, leave the handler, then
clear. This leaked about 11 GB per retry. Fixed in `probe_batch_size()` and
`TrainJob._plan_and_train()`.

### 4.3 Probe memory with a realistic sequence length
Probing at `MAX_SEQ_LEN` (1024) overestimates 3–4×; book chunks are ~300–450 tokens.
`realistic_seq_len()` uses the 95th percentile of the real dataset.

### 4.4 Probe the LoRA-wrapped model
Without LoRA, PyTorch builds gradients for every parameter and the measurement is
meaningless. `_attach_lora()` runs **before** `probe_batch_size()`.

### 4.5 Activation memory scales with `intermediate_size`
Qwen2.5-1.5B has hidden 1536 but intermediate **8960**, so using hidden width
underestimated memory 6×. Measured truth: **2.43 GB per sample** at 384 tokens with
LoRA; the formula constant **19** is calibrated from that.

### 4.6 Use the right VRAM number
`memory_allocated()` reports the allocator's live figure, not device usage. Use
reserved for "this process" and NVML for device-wide; never present NVML used as if
it were all the app's.

### 4.7 Reasoning models burn the budget and return nothing
A reasoning model returned `content=""` with thousands of characters of
`reasoning_content` and `finish_reason=length`. `/no_think` and
`chat_template_kwargs.enable_thinking=False` both failed; `reasoning_effort: "none"`
worked (1.5 s instead of 13 s). Always set it, set a high `max_tokens`, and check
`finish_reason`.

Not every provider accepts that flag: **xAI rejects it with a 400**. The client now
detects that refusal, remembers it for the session, and retries once without the
flag. Do not remove that fallback.

### 4.8 Raw-text fine-tuning destroys assistant behaviour
Measured: base Qwen2.5-1.5B answered "What is 2+2?" correctly; after 17,820 steps on
raw book text the same adapter rambled about favourite colours at a fine-looking
loss. Q&A in chat format plus general-instruction mixing is required. Raw text stays
opt-in.

### 4.9 LM Studio ports
The public OpenAI-compatible server is `http://127.0.0.1:1234/v1`. A `llama-server`
process may also listen on a random internal port with `--api-key`; ignore it.

### 4.10 Teacher and student cannot share the card
A 9B GGUF took 15.1 GB of 16.3 GB, leaving ~940 MB. The pipeline must be phased:
generate with the teacher, free the card, train, then reload the teacher to grade.
`load_local_teacher()` also waits until the model appears in `lms ps`, because
"loaded successfully" is not the same as ready to answer.

### 4.11 Load the teacher with headroom
`lms load --gpu max` lets the teacher hold 15.5 of 15.9 GB and leaves it no room for
its own long generations; a quiz request then stalls indefinitely. Load with
`--gpu 0.78 --context-length 4096` (7.9 GB used, 8.1 GB free).

**The context window has to hold prompt plus reply.** The largest prompt the app
sends measures about 1,000 tokens with a real Qwen tokenizer; a real 14-question
reply ran to 1,979 output tokens. At 2048 the same reply was cut off mid-sentence,
became unreadable JSON, and every question in it was lost. At 4096 it finished with
room to spare. The reply budget is therefore capped at 2,800, not 3,200, so the
worst case (1,000 + 2,800) stays inside 4,096. `tools/context_check.py` fails if
either number drifts out of step, including the number quoted in the README.

### 4.12 The learning rate that looks reasonable is too high
On 40–120 question datasets, 1.5B improves at **2e-5** and collapses at 5e-5 or
1e-4. A controlled test on one topic: 2e-5 took 84.49 → 89.62 and was kept; 5e-5
took 84.49 → 69.23 and was discarded. Test the rate before blaming the data.

### 4.13 Score the quiz deterministically
Sampling at temperature 0.7 moved the same model's score from 61.79 to 66.03 on the
same quiz. Quiz answers use greedy decoding; training and chat still sample.

### 4.14 Keep the quiz big enough to mean something
An 8-question quiz swings 10 points for no reason. `ensure_topic_test` builds 12
open + 8 short questions in batches; a 25-question quiz graded repeatedly came out
identical every time.

### 4.15 A quiz cannot be graded by the model that wrote it, unopposed
Open answers carry 1–3 short keyword facts, checked by text match with no model
involved, and the teacher only supplies a verdict. Bounds: every fact present means
a "wrong" verdict costs only a few points; facts missing means a generous verdict
cannot pass. A wrong number always scores zero, whatever the verdict says.
`eval_logic_test.py` locks all of this.

### 4.16 "Source-backed" has to mean the page is about the question
Early grounding cited *Empire of Trebizond* for a question about Constantinople, and
answered a 1204 Fourth Crusade question from a 1453 page. A page now has to name a
distinctive word from the question, not be a list/index page, contain the facts, and
agree on the year. Otherwise the question is Unverified.

### 4.17 Compare with the model the round started from
The keep rule once compared against an all-time best that starts at 0, so a round
that made the model worse was still "kept". `should_keep(before, after)` compares
with the round's own starting model, and the headline quotes the same kind of score
that decided it (verified when there are 10+ verified questions).

### 4.18 Do not let a stray branch overwrite the quiz
The review-pause block once had an `else` that replaced the grounded quiz with the
old book-era test set whenever review was skipped, which showed up as "0 verified
questions and no general score". Keep that path guarded.

### 4.19 Free the GPU before measuring anything
A stale reserved cache makes a fresh run believe it has almost no memory and
collapse to batch size 1. `TrainJob._run()` calls `_clear_vram()` before the cap is
computed.

### 4.20 Score noise hid a real problem
Runs that "made the model worse" were often the learning rate, not the data. Check
4.12 before trusting a bad score.

### 4.21 "Teacher" means *this run's* teacher
The video-memory panel used to label any model sitting in LM Studio as "Teacher — on
the card now". With a cloud teacher that was simply false: the run showed 6.10 GB of
"teacher" on a run that never loaded one, because a Qwen model had been left loaded
from unrelated testing. `gpu.set_teacher_kind(local)` now records what kind of
teacher the run has, and a cloud run reports those bytes as
`idle_lmstudio_gb` instead, with the grey "Windows and your other apps" slice
reduced to match so the numbers still add up. The kind is stored on the run record
and restored on restart, because the live flag is module state and is lost when the
server restarts. `tools/vram_attribution_check.py` locks all of it.

### 4.22 A long step must report a number, not just a name"Preference rounds" covered three separate long steps (the student sampling answers,
the teacher comparing them, a short DPO pass) and reported nothing in between, so
the screen looked hung for minutes. Every long loop now calls `_set_progress(done,
total, label)`, which rewrites the message as
`Round 1: scoring the new model · 42 of 204 answers`, and the page shows a live
counter plus a bar scaled by the real fraction. Notes:
- **Never call `_save()` per answer.** It shells out to LM Studio and rewrites files;
  the live event stream already reads this state in memory once a second.
- **Keep progress lines out of `stages`.** They are a live number, not a stage; the
  `_save_record` guard skips any message with `progress_total` set, otherwise the
  timeline fills with one line per answer.
- **Strip the progress suffix before matching a stage name.** The suffix made every
  counting message fall through to a generic "Working"; it is removed by its own
  shape (`· 42 of 204 answers`) rather than by splitting on `·`, because some real
  stage text ("42 of 204 questions · writing Delta-V...") contains the same separator.

### 4.23 A digit inside a name is not a number
A wrong answer scored **10.0/10** on the AM5 run. It was not the teacher's fault: the
teacher was never asked. Short answers are marked exactly, and two defects in
`exact_points` were handing out full marks.

- `_NUM` had no word boundaries, so the key `DDR5` matched the digit `5` *inside the
  word*, and the answer took the number-grading path. **A key with digits in a name
  must be compared as a name.** A key is graded as a bare number only when the whole
  key is a number (`_NUM.fullmatch`).
- `numeric_match` compared only the **last** number in the key, so any reply
  containing that digit anywhere scored. It now requires **every** number in the key,
  and numbers must be standalone tokens: `AM5` does not satisfy `5.0`, and `DDR4`
  does not satisfy `DDR5`. (`RTX 5070 Ti` is not a `5`.)

Measured effect on the AMD AM5 run: the student answered `16GB DDR4` to `DDR5` and
"not PCIe 5.0" to a PCIe 5.0 key, and both scored 10.0. Recomputing the whole run with
the fix moved the topic score **25.12 → 14.40**. The general slice did not move
(66.67), because its maths keys were already bare numbers.

Two related fixes:
- **Validate short answers, not just facts.** The prompt asks for a short answer of at
  most 6 words, but Grok returned a whole sentence as the key. Graded exactly, only a
  verbatim copy could score, so `_add` now demotes an over-long `short` answer to an
  `open` question, where a judge marks it on meaning.
- **Name the check.** Exact items left `checks` empty, so the screen printed
  "no verdict" over a real, deterministic 0/10 — which reads as if grading had failed
  and the points were a guess. Exact items now record `basis: "exact"`, and the page
  says `answer not found — key was "DDR5"` or `exact match`.

`tools/exact_match_check.py` locks all of it, including the two literal answers from
the run that scored 10.0.

### 4.24 One job object per server is fine; one job object per *run* is not
`_job()` built a single `DistillJob` and reused it for the life of the process. A
finished run keeps its whole state (topic, scores, stages, graded rows), so starting
a new topic showed the previous run's numbers and the only way to run anything else
was to restart the server. `start_run` now asks for `_job(fresh=True)` once the
current job has stopped or finished, and only reuses it while it is genuinely
working. `plan_run` already refused to carry state across topics, so the leak was
the reused job object, not the resume logic.

### 4.25 Stop has to be checked inside every long loop
Pressing Stop during scoring did nothing: `_score` answers every quiz question and
then grades every one, and the flag was only read between stages. On a 40-question
quiz that is up to 80 teacher calls, so the screen looked hung and a new run stayed
blocked behind the old one. Stop is now checked in:
- answering (`_score`), before each answer;
- grading (`score_answers(should_stop=...)`), before each answer;
- writing the quiz (`ensure_topic_test`), between batches;
- source grounding (`ground_quiz`), before each item;
- the key check (`answer_key_check`), before each item.

Measured: Stop went from "minutes, then it finished anyway" to **4 seconds**.
A stop that arrives before any round starts ends the run (`complete = True`) rather
than falling into training. `tools/run_isolation_check.py` proves a set flag grades
nothing and an unset flag still grades everything.

### 4.26 Never describe a cloud teacher in LM Studio's terms
"Test teacher" against xAI answered *"LM Studio is running but no model is loaded"*
and then advised changing the context in LM Studio, which is nonsense for a cloud
model. The no-model message, the slow-teacher tip, and the empty-reply message are
now split on whether the address is local. The OpenAI client's useful sentence lives
in `exc.body`, not `str(exc)`, so `friendly_teacher_error` reads it: a bad key now
says "rejected the API key" instead of "Error code: 400", and an unexplained failure
quotes the provider's own words.

### 4.27 A deleted run must stay deleted, and a stop is not "done"
Two related leaks found while cleaning up after the fix in 4.24:
- `runs.delete()` removed the index row but deliberately left `runs/<id>/` on disk.
  A job that was still finishing would then `_save()` the stale record and put the
  deleted run straight back in the history. Delete now removes the folder as well.
- `_save_record` derived status from `stopped_reason`, which is reserved for
  *failures*. A clean user stop left it empty, so the run was filed as **done** on
  disk while the screen said stopped. Both now ask the stop flag, exposed as
  `DistillJob.stop_requested`.

### 4.28 A sync generator with time.sleep can freeze the whole app
`/api/events` was a plain `def` generator looping `while True` with `time.sleep(1)`.
Starlette runs a **sync** generator one `next()` at a time in the AnyIO thread pool,
and `time.sleep` holds that pooled thread for the whole second. The generator never
returned, so every abandoned tab, page reload, or closed window parked one thread
**forever**.

Measured on this machine, before the fix:

| Streams held open | Threads | `/api/settings` | `/` |
|---|---|---|---|
| 1 | 9 | 60 ms | — |
| 40 (the pool size) | 59 | timed out | **8,630 ms** |

`py-spy dump` showed it plainly: 40 `events.<locals>.stream` frames parked in the
pool, every thread idle, CPU at 0%. The GUI hung because no threads were left to
answer anything, not because anything was computing.

The fix has three parts, and all three matter:
- **Async generator** with `await asyncio.sleep(1)`, so no thread is held while waiting.
- **`request.is_disconnected()`** each tick, so a closed tab ends its stream instead of
  waiting for garbage collection.
- **Blocking work moved to `run_in_threadpool`**, and `lms ps` (about 240 ms of
  subprocess start-up) cached for one second in `models_io.loaded_local_models_cached`.
  Without the cache, 70 streams meant 70 subprocess spawns a second, all queuing for
  threads; the screen still crawled even after the generator was async.

After the fix, with 70 streams held open: latencies settle to 4–22 ms and threads
drain back to baseline. 25 abrupt disconnects leave **zero** CloseWait sockets.
`tools/event_stream_check.py` covers it; it needs a running server, so it is not part
of `run_all_tests.py`.

### 4.29 A running job has to be visible on every screen
The New run form looked idle while a run was in progress. Pressing Start produced
only "A run is already going" — no topic, no controls, no way to see it. That reads
as a broken app rather than a busy one.

There is now a sticky **run bar** under the header on every screen, shown whenever a
run exists: the topic, what it is doing, a percentage, the spend, and **Pause/Resume**
and **Abort**. Pressing it opens the run screen. A refused Start names the run and
points at the bar instead of being a dead end.

Two things worth remembering:
- **Pause is cooperative**, not a thread kill. Long loops call `_wait_if_paused()`
  between units of work (one answered question, one graded answer, one quiz batch),
  so a pause lands within a step rather than mid teacher call. `stop()` clears the
  pause flag, otherwise a stopped run would sit parked in the pause loop forever.
- **Pause has to be in every long loop.** It was first wired into answering and
  grading only; pausing during source grounding kept spending teacher calls behind
  the user's back and then left the run at "Idle." It is now in `ensure_topic_test`,
  `ground_quiz`, `answer_key_check` and `score_answers`.
- **Resume restores the last real message.** `phase` is only set once per stage and
  is still "Idle." during quiz writing, so resuming from phase alone showed "Idle."
  on a run about to carry on. `_last_live_message` keeps the last real line.

The percentage is computed once in `server/main.py::_run_percent`, so the bar and the
run screen can never quote different numbers. `tools/run_bar_check.py` covers all of
it, including the pause flag never being left set after a stop.

---

## 5. Project Gutenberg

`www.gutenberg.org` returns HTTP 503 from some networks and `gutendex.com` times out
often. `library.py` tries, in order:

```
https://gutenberg.pglaf.org/cache/epub/{id}/pg{id}.txt
https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt
https://www.gutenberg.org/files/{id}/{id}-0.txt
```

The first is the official mirror and served every id tested: 11, 1342, 84, 2701,
1661, 98, 345, 5200, 132, 2680.

---

## 6. Security posture

- API keys live only in `%LOCALAPPDATA%\DistillStudio\settings.json`, outside the
  project, written with user-only permissions where the OS allows it.
- The server binds `127.0.0.1` only. There is no share or public mode.
- `trust_remote_code` is never passed to `from_pretrained`, so a repo id typed into
  the custom box cannot execute code.
- Adapters are loaded with `peft.PeftModel.from_pretrained` from local paths only;
  treat `data/adapters` as trusted input.
- `.gitignore` excludes `data/`, books, weights, checkpoints, logs, exports, and
  `settings.json`. Nothing sensitive was ever committed: the full history was
  scanned for keys, tokens, and personal paths before making the repo public.

---

## 7. Known weaknesses

1. **Source lookup is best-effort.** "Source-backed" means the key facts were found
   on the linked page, not that the page is the final authority.
2. **About half a quiz comes back unverified** with a small local teacher. That is
   reported separately and never counted as verified.
3. **The separate grader is wired but unproven.** Settings saves its address, model
   and key, and its cost goes through the cap, but no real second-model grading run
   has been measured.
4. **The My Models regression check is only as good as the older quiz.** It
   re-scores that topic's saved questions; if the quiz was mostly unverified, the
   guard is weak.
5. **A gated Hugging Face model cannot be trained** without an access token. Gemma 3
   is gated, so its GGUF in LM Studio is inference-only.
6. **Custom Hugging Face models** are mapped from a name/architecture table in
   `catalog.py`. An unlisted 4B model is refused rather than guessed.
7. **`torch.compile` on Windows** is untested in a real run; it is wrapped so a
   failure falls back with a visible note.
8. **Batch size is deliberately conservative** (3 rather than the measured 4 on this
   card). Correct but about 25% slower; do not nudge it upward by guessing.
9. **Tiny-from-scratch** trains and saves but produces gibberish after a few steps,
   which is expected for a randomly initialised 50M model.
10. **The Gradio screen and the Library** remain in the repo unmaintained.

---

## 8. Next steps

1. Measure the separate-grader option for real, and compare it with grading by the
   teacher.
2. Raise the share of general instruction data, or widen the general slice, so
   general ability stops dipping on small models.
3. Re-run a longer overnight topic (200+ questions) to see how often a round is
   actually kept.
4. Decide whether to remove Gradio, the Library, and `pandas`, or keep them behind a
   flag.

---

## 9. Session log

| When | What |
|---|---|
| 2026-12-03 14:19 | Environment created with `uv venv --python 3.12`, torch cu128 installed |
| 2026-12-03 14:30 | GPU gate passed: sm_120, bf16, 94.4 TFLOP/s |
| 2026-12-03 14:40 | Library engine built and smoke tested |
| 2026-12-03 15:03 | **BUG**: batch probe took minutes and pinned VRAM (4.1, 4.2) |
| 2026-12-03 15:11 | Fixed VRAM cap, no-clear-in-except, realistic seq len, probe after LoRA |
| 2026-12-03 15:18 | Removed `trust_remote_code` and re-verified loading |
| 2026-12-03 15:21 | First real 1.5B training run in the UI, RAM flat |
| 2026-12-04 12:10 | Repo connected to GitHub; books, weights and settings kept local |
| 2026-12-04 12:39 | Topic-only generation: 203 questions, 0 unreadable replies |
| 2026-12-04 13:38 | Held-out quiz, filtered from training by question text |
| 2026-12-04 13:45 | Real token spend and a cap that stops before the call |
| 2026-12-04 13:55 | Preference rounds (best-of-N then DPO), kept only if better |
| 2026-12-04 14:20 | 3B QLoRA run: 14.2 GB peak, loss 3.84 → 1.50 |
| 2026-12-04 14:49 | GGUF export verified inside LM Studio |
| 2026-12-04 15:05 | `setup.bat` on a fresh clone, then a 500 on every request from a telemetry version mismatch; telemetry disabled |
| 2026-12-04 16:08 | Full overnight run: Byzantine Empire, 59.67 → 65.33 kept |
| 2026-12-04 17:40 | Bug sweep: keep rule, UI run start, duplicate teacher loads, stale cache |
| 2026-12-05 02:24 | New screen and durable run history |
| 2026-12-05 02:56 | Deterministic quiz scoring |
| 2026-12-05 03:30 | Learning rate lowered to 2e-5 after a controlled comparison |
| 2026-12-05 08:45 | Source-backed answer keys; grading billed; VRAM split; disk cleanup |
| 2026-12-05 12:35 | Renamed to DistillStudio, with compatibility for old data |
| 2026-12-05 13:40 | Price table refreshed to official Dec 2026 rates; exact-then-longest matching |
| 2026-12-05 14:02 | Student picker shows every installed model and says why one cannot be used |

The entries above stop at 14:02 because the times came from the working session.
Everything after that is recorded in the narrative sections above, which are the
complete record and carry the real commit times:

| When (git) | What |
|---|---|
| 2026-12-05 13:22 | A provider that rejects `reasoning_effort` still works as a teacher (4.7) |
| 2026-12-05 14:04 | DistillStudio app merged into `main` |
| 2026-12-05 14:21 | Idle GPU memory is Windows', not the app's |
| 2026-12-05 14:56 | Teacher context documented at 4096, reply budget 2,800 (4.11) |
| 2026-12-05 15:05 | An idle LM Studio model is not "the teacher" (4.21); live progress counts (4.22) |
| 2026-12-05 15:12 | Short answers scored exactly: digit inside a name is not a number (4.23) |
| 2026-12-05 15:20 | One job per run, Stop inside every loop, cloud wording (4.24–4.26) |
| 2026-12-05 15:27 | A stop is recorded as stopped, and a deleted run stays deleted (4.27) |
| 2026-12-05 15:54 | v0.1.0 release pass: README, HANDOFF, version, GPU check, tools path |
