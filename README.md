<p align="center">
  <img src="web/screenshot.png" alt="EasyDistill start screen" width="760">
</p>

# EasyDistill

**Overnight topic distillation for normies, with a before/after score.**

Pick a topic. Pick a small model to keep on your PC. Pick a teacher, set a dollar
cap, click Start, and go to bed. In the morning you get a score from before the run
and a score after it, the answers side by side, and a model file you can load in
Ollama or LM Studio.

Most fine-tuning tools assume you know what a LoRA rank is. EasyDistill assumes you
don't, and it refuses to tell you a model improved unless a fixed quiz proves it.

<p align="center">
  <img src="web/screenshot-results.png" alt="EasyDistill results screen" width="760">
</p>

## Install, in three steps

1. Install **git** if you don't have it, then download this folder (or
   `git clone` it).
2. Double-click **`setup.bat`**. It installs everything into the folder, including
   a private Python and the CUDA build of PyTorch. The first time takes about
   6 minutes on a good connection. Re-running it later is safe and fast. It offers
   to put a shortcut on your desktop.
3. Double-click **`EasyDistill.bat`** (or the desktop shortcut). Your browser opens
   the app at `http://127.0.0.1:7861`.

Nothing is sent to any server. The address above only exists on your machine.

## What you need

| | |
|---|---|
| GPU | NVIDIA with **16 GB** or more. RTX 40- or 50-series. CUDA 12.8+ |
| RAM | 32 GB recommended, 48 GB comfortable |
| Disk | ~10 GB for the app, PyTorch, and one small model |
| Teacher | A local model in **LM Studio** or **Ollama** (free), or a cloud API key |

A 3B model is the sweet spot. This project measured Qwen2.5-3B at **14.2 GB** peak
VRAM, and 1.5B at well under half that.

## Your student can be a model you already have

The student list includes the two built-in Qwen choices **and anything installed in
LM Studio or Ollama**. A GGUF file cannot be trained, so EasyDistill finds the
matching original weights on Hugging Face and trains those instead. Models too big
for your card are listed with the reason rather than quietly skipped, and an
unrecognised model is refused instead of guessed at. You can also type any Hugging
Face repo id.

## How the before/after score works

This is the part that makes the app worth using:

1. Before training, the teacher writes a hidden quiz on your topic: open questions
   plus short-answer questions.
2. Any question that appears in the quiz is removed from the training data by
   question text, so the model cannot memorise the answers.
3. The student answers the quiz. Open answers are graded by the teacher on
   correctness, reasoning, and clarity, each 0–10. Short answers are checked
   exactly.
4. A few general questions (arithmetic, a simple instruction) are scored separately
   so you can see if the model got worse at being an assistant.
5. After training, the same quiz is asked again. A round is only kept if it beat
   the model it started from. Otherwise the checkpoint is discarded and the next
   round starts from the last good one.

The score is stable: a 25-question quiz graded three times on the same answers
scored **77.20** every time, a spread of **0.00**.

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
current step and keeps everything saved.

Every run is written to disk as it happens, so a morning result survives a crash, a
restart, or closing the browser. The **History** tab lists past runs and reopens
any of them, including ones that failed or were stopped, with a chart of before
versus after by round.

## Your data stays yours

- Books, extracted text, questions, adapters, checkpoints, and exports live in
  `data/` and are git-ignored.
- API keys live in `%LOCALAPPDATA%\EasyDistill\settings.json`, outside the project.
  They are never written into code, logs, or adapters.
- The web server listens on `127.0.0.1` only. There is no sharing mode.
- No model can run arbitrary code: `trust_remote_code` is off.

## The old screens

The Gradio interface is still there while the new screens reach parity. Run
`.venv\Scripts\python.exe app.py` and open `http://127.0.0.1:7860` if you want it.
`HANDOFF.md` is the build log and the record of what has actually been verified.

## License

MIT. See [LICENSE](LICENSE).
