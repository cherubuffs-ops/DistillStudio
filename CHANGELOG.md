# Changelog

All notable changes to DistillStudio are recorded here. The version comes from
`distillstudio/__init__.py`, which is the only place it is defined.

## v0.1.0 — 2026-12-05

The first public release of the Windows app.

- **Pick a topic, a small local student, and a teacher.** The teacher can be a model
  on this PC (LM Studio or Ollama) or any OpenAI-compatible cloud API. A dollar cap
  is set before the run starts.
- **The score is a hidden quiz, taken before and after training.** The quiz is
  written before any training and removed from the training data by question text,
  so the model cannot memorise it. A round is kept only if it improved on the model
  it started from; otherwise the checkpoint is discarded.
- **Answer keys are grounded, not just the teacher's opinion.** Keys can be
  source-backed (from Wikipedia or wikis and notes you choose) or computed exactly
  with sympy. Anything the teacher wrote from memory is labelled unverified and
  scored separately.
- **Grading combines facts with a verdict.** Open answers carry short checkable
  facts, so a teacher that is too generous cannot pass a wrong answer and a teacher
  in a bad mood cannot zero a right one.
- **My Models, so a second topic cannot quietly erase the first.** A saved model can
  be the starting point for a new topic, and the new topic is only kept if the older
  topics still score well.
- **GGUF export** with one click, ready to load in LM Studio or Ollama.
- **The run screen shows who is using video memory** — the student, this run's
  teacher, Windows and other apps, and the free remainder — plus live progress for
  long steps.
- **The spend cap covers every teacher call**, including writing the quiz, checking
  the answer keys, and grading, not only the training questions.

### Notes

- Built-in API prices are reference values from about early December 2026. Providers
  change prices, so **you are responsible for checking your provider's pricing page
  and entering the correct prices**. The cap is only as accurate as those numbers.
- Training needs an NVIDIA GPU. AMD and Intel GPUs are not supported yet.
