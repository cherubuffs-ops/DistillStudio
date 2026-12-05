<p align="center">
  <img src="web/screenshot.png" alt="DistillStudio start screen: type a topic, then pick the models and a budget" width="760">
</p>

# DistillStudio

DistillStudio (formerly EasyDistill).

**Overnight topic distillation for non-ML engineers, with a before/after score.**

Pick a topic. Pick a small model to keep on your PC. Pick a teacher, set a dollar
cap, click Start, and go to bed. In the morning you get a score from before the run
and a score after it, the answers side by side, and a model file you can load in
Ollama or LM Studio.

Most fine-tuning tools assume you know what a LoRA rank is. DistillStudio assumes you
don't, and it refuses to tell you a model improved unless a fixed quiz proves it.

<p align="center">
  <img src="web/screenshot-results.png" alt="DistillStudio results screen" width="760">
</p>

## Install, in three steps

1. **Get the code.** Install [git](https://git-scm.com/download/win) if you don't
   have it, then either `git clone` this repo or use **Code → Download ZIP** on
   GitHub and unzip it somewhere permanent (not your Downloads folder).

2. **Install.** Double-click **`setup.bat`**. It installs everything into the
   project folder: a private Python 3.12, the CUDA build of PyTorch, the app's
   packages, and the small llama.cpp tools used for GGUF export. It finishes by
   running a GPU check and offers to put a shortcut on your desktop. The first run
   takes about 6 minutes on a good connection; running it again later is safe and
   fast.

3. **Run.** Double-click **`Start-DistillStudio.bat`** (or the desktop shortcut).
   Your browser opens the app at `http://127.0.0.1:7861`.

The DistillStudio window itself only exists on your machine: the address above is
never reachable from another computer. If you choose a cloud teacher, the prompts it
writes go to that provider, which is what the next note covers.

**Before your first run** you need a teacher. Install
[LM Studio](https://lmstudio.ai), download a model around 7B to 14B (depending on how
much VRAM you have), set the context window to **4096** (see the next section), open
its **Developer** tab and start the local server (port 1234), then load the model. In
DistillStudio, leave the teacher model box blank and press **Test teacher**.

### How much context the teacher needs

Set LM Studio's context length to **4096**. That is the smallest value measured to
work reliably; the app itself loads teachers at 4096.

Context has to hold the prompt plus the whole reply in one window. The biggest prompt
the app sends is about **1,000 tokens** (a topic, a subtopic, up to 20 questions to
avoid repeating, and optional reference notes). The biggest reply it will accept is
**2,800 tokens**, and a real 14-question reply ran to **1,979 tokens**. At a window of
2048 that same reply was cut off mid-sentence, became unreadable JSON, and all 14
questions were lost; at 4096 it completed with room to spare.

| Context | Result |
|---|---|
| 2048 | Too small: long replies get cut off and are thrown away |
| **4096** | **Works. Recommended minimum** |
| 8192 or more | Fine if you have VRAM to spare, but not needed |

Larger context costs VRAM, which on a 16 GB card is the difference between the
teacher loading comfortably and not loading at all. If LM Studio refuses to load the
model, lower the context or pick a smaller teacher rather than increasing it.

## What you need

| | Minimum | Tested on |
|---|---|---|
| OS | Windows 10 or 11 | Windows 11 (10.0.26200) |
| GPU | NVIDIA with **12 GB** VRAM, CUDA 12.8+ | RTX 5070 Ti, 16 GB (Blackwell sm_120) |
| RAM | 24 GB | 48 GB |
| Disk | ~10 GB for the app, PyTorch, and one small model. SSD strongly recommended. | |
| Python | 3.12 (the installer handles this) | 3.12.9 |
| Teacher | LM Studio, Ollama, or any OpenAI-compatible API | LM Studio |

RTX 50-series cards need a PyTorch build for CUDA 12.8 or newer; `setup.bat` installs
that for you. **12 GB is enough for a small student** in the ~1.5B class.
A 3B student took about **14 GB** on the test machine: this project measured
Qwen2.5-3B at **14.2 GB** peak VRAM and Qwen2.5-1.5B well under half that. So 12 GB
is the floor for a 1.5B student, not a promise that every student size fits.

**Requirements:** Windows 10 or 11, an NVIDIA GPU for training (12 GB or more
recommended), and LM Studio (or another OpenAI-compatible teacher). **AMD and Intel
GPUs are not supported for training yet.**

## Your student can be a model you already have

The student list includes the two built-in Qwen choices, **anything installed in
LM Studio or Ollama**, and **any model you have trained here before**.

A GGUF file cannot be trained, so DistillStudio finds the matching original weights on
Hugging Face and trains those instead. Models too big for your card are listed with
the reason rather than quietly skipped, and an unrecognised model is refused instead
of guessed at. You can also type any Hugging Face repo id.

## My Models: learn a second topic without forgetting the first

Every time a round is kept, the model is saved under **My Models** with a card:
what it learned, its before and after scores, and which model it came from.

Pick a saved model as the student for a new topic and it continues from what it
already knows. About a fifth of the training data replays the earlier topics, and the
new topic is only saved if no older topic's quiz drops by more than five points. So a
model cannot quietly forget volcanoes while learning earthquakes. The **History**
tab shows the family tree.

## A note on cloud teachers

A cloud teacher is usually stronger, and it costs real money. Two things to know:

- **Follow each provider's terms of use.** If you use a cloud API as the teacher, it
  is up to you to follow that provider's terms. Some providers don't allow their
  outputs to be used for training other models. Open-weight teachers like Qwen,
  DeepSeek, and Mistral don't have this problem, and a local teacher costs nothing.
- **Check the price box.** If DistillStudio does not recognise the model name, it asks
  you for the price per million tokens and refuses to start until you enter it. It
  will not guess zero, because a $2 cap that cannot see the price is not a cap.

Every teacher call counts against the cap, including writing the quiz, checking the
answer keys, and grading — not just writing training questions.

### About the built-in prices

The default prices are **reference values from about early December 2026**, checked on
December 5, 2026 from each provider's official pricing page:

[OpenAI](https://developers.openai.com/api/docs/pricing) ·
[Anthropic](https://platform.claude.com/docs/en/about-claude/pricing) ·
[Google Gemini](https://ai.google.dev/gemini-api/docs/pricing) ·
[DeepSeek](https://api-docs.deepseek.com/quick_start/pricing/) ·
[xAI Grok](https://docs.x.ai/developers/pricing) ·
[Mistral](https://docs.mistral.ai/inference/pricing) ·
[Alibaba Model Studio](https://www.alibabacloud.com/help/en/model-studio/model-pricing) ·
[Moonshot Kimi](https://platform.kimi.ai/)

Providers change prices, so **you are responsible for checking your provider's
pricing page and entering the correct prices**. The spend cap is only as accurate as
those numbers.

The table holds standard or base-tier rates for short-context requests, at peak
pricing where a provider has peak and off-peak rates, so the cap cannot under-estimate.
Prices you edit yourself are never overwritten by an update. If you mostly run
off-peak (DeepSeek, for example), you can lower that row yourself.

## How the before/after score works

This is the part that makes the app worth using:

1. Before training, the teacher writes a hidden quiz on your topic: open questions
   plus short-answer questions.
2. For each open question it also writes 1–3 **short checkable facts** (a word or
   number a correct answer must contain), for example `evaporation` or `1919`.
3. Any question that appears in the quiz is removed from the training data by
   question text, so the model cannot memorise the answers.
4. The student answers the quiz. **Short answers are checked exactly, with no model
   involved.** Open answers are marked two ways: how many of the required facts
   appear, and the teacher's verdict (correct / partial / wrong).
5. The two are combined so neither can cheat. A teacher that says "correct" about a
   wrong answer cannot pass it, because the facts are missing. A teacher in a bad
   mood cannot zero a correct answer, because every fact is there.
6. A few general questions (arithmetic, a simple instruction) are scored separately
   so you can see if the model got worse at being an assistant.
7. After training, the same quiz is asked again. A round is only kept if it beat
   the model it started from. Otherwise the checkpoint is discarded and the next
   round starts from the last good one.

### Why you can trust it even with a small teacher

The teacher writing the quiz is usually a smallish local model, so it will
occasionally misjudge an answer or write a weak question. DistillStudio is built with
that in mind rather than pretending otherwise:

- **Keys are checked against real sources.** When the quiz is written, each question
  is looked up in Wikipedia (or wikis and notes you choose), and the answer key is
  written from that snippet. Every question is labelled:
  - **Source-backed** — with a link you can open,
  - **Computed** — maths solved exactly with sympy,
  - **Unverified** — the teacher's own memory, so a rough guide only.
- **The review screen shows the evidence.** Before training, you can read every
  question, open its source, delete the bad ones, or paste your own.
- **Most of the mark is objective.** Short answers are exact matches. Open answers
  are scored mainly by whether the stated facts are present, which needs no judgement.
- **The teacher is never the only opinion.** Its verdict is combined with the fact
  check, and a generous or grumpy verdict is bounded by it.
- **The score is split honestly.** Results show the verified score and the unverified
  score separately, never blended into one flattering number.
- **You can spot-check the grader.** Ten graded answers with agree/disagree buttons,
  and the percentage is saved with the run.
- **Answers are generated the same way every time**, so a score change means the
  model changed, not the dice.
- **Bad rounds are thrown away**, and a round that wrecks general ability by more
  than 15 points is discarded even if the topic score rose.

The scores are therefore lower and more believable than a teacher-only judge gave.
A run that used to report 65 was really around 50 once the fact check was added.

## A real run, with the uncomfortable part left in

This is the actual result of one overnight run on this machine, copied from the
report it wrote. Nothing is rounded up.

| | |
|---|---|
| Topic | the Byzantine Empire |
| Student | Qwen2.5-1.5B-Instruct |
| Teacher | `qwen/qwen3.5-9b` in LM Studio, on this PC |
| Cap | $0.50 |
| Questions written | 123 |
| Topic score | **59.67 → 65.33** (+5.66) |
| General-ability score | **100 → 75** |
| Spent | **$0.00** (local teacher) |
| Wall clock | **9.1 minutes** |
| Result | Kept, because the topic score went up |
| Exported file | Q4_K_M GGUF, 940 MB |

**It got better at the topic and a little worse at being a general assistant.**
All three arithmetic questions still passed. The one it failed was "Reply with
exactly this one word and nothing else: pineapple", where it answered `fruit`.
That is a small slice of four questions, so read "100 → 75" as "it broke one
instruction it used to follow", not as a measured 25% collapse.

That run was scored on a four-question general slice, which is what the app used at
the time. The app now uses **12** short general questions, so a single miss costs
about **8 points** rather than 25. The numbers in this table are the real ones from
that December 4 run and have not been rescaled.

This is the honest trade a focused fine-tune makes, and it is why the general
slice exists and why it is reported separately instead of folded into one
flattering number. If a run improves the topic but hurts a general answer you
care about, do not keep it.

## The overnight run

1. The teacher writes a topic outline, then questions with step-by-step reasoning.
   You don't need any books: a topic is enough. Your own books can optionally be
   used as reference notes.
2. Training mixes about 30% general instruction data (Dolly-15k) with your topic
   data, so the model keeps its assistant manners.
3. Optional preference rounds: the student answers each question twice, the teacher
   picks the better answer, and those pairs train a DPO pass. The pass is only kept
   if it beats the round before it.
4. Every round continues from the best model so far.
5. The winner can be exported to GGUF with one click and imported into LM Studio
   (or registered with Ollama using the generated `Modelfile`).

## Watching it happen

The run screen shows the current stage, a stage-by-stage timeline, round, question
count, money spent, and the best score so far. A **Stop** button halts after the
current step and keeps everything saved. Before training starts, the run pauses on a
**Review the quiz** screen so you can read it, open the sources, and delete anything
that looks wrong — or tick **Skip quiz review** for a fully overnight run.

It also shows **video memory split by who is using it**: the student, the local
teacher, and everything else on the desktop, with the free remainder. Windows does
not report per-program GPU memory, so DistillStudio measures each side while it is
loaded and reports them honestly rather than showing one opaque total. The teacher
and student take turns on the card, which is why the total moves as the run
progresses.

<p align="center">
  <img src="web/screenshot-vram.png" alt="DistillStudio video memory panel showing the student, this run's teacher, Windows and other apps, and free memory" width="760">
</p>

Every run is written to disk as it happens, so a morning result survives a crash, a
restart, or closing the browser. The **History** tab lists past runs and reopens
any of them, including ones that failed or were stopped, with a chart of before
versus after by round.

## Disk space

Training saves a small adapter; exporting one needs a full merged copy of the base
model next to the GGUF. Those merged copies are the biggest thing on disk and are
not needed once the GGUF exists. **Settings → Disk space** shows where the space
went and can remove the merged copies only, leaving every exported model and saved
adapter alone.

## Your data stays yours

- Books, extracted text, questions, adapters, checkpoints, and exports live in
  `data/` and are git-ignored.
- API keys live in `%LOCALAPPDATA%\DistillStudio\settings.json`, outside the project.
  They are never written into code, logs, or adapters.
- The web server listens on `127.0.0.1` only. There is no sharing mode.
- No model can run arbitrary code: `trust_remote_code` is off.

## The old screens

The Gradio interface is still in the repo and runs on port 7860
(`.venv\Scripts\python.exe app.py`), but it is not the product and is no longer
maintained. Everything below describes the DistillStudio screen on port 7861.

`HANDOFF.md` is the engineering record: what was measured on real hardware, which
bugs cost time, and what not to change without testing. It is written for whoever
works on the code next.

## License

MIT. See [LICENSE](LICENSE).

## Credit

Made by cherubuffs-ops with heavy assistance from DeepSeek V4.1 Flash 1017 Max and Grok 4.7 in Grok Build (Cursor) IDE.
