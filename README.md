# EasyDistill

**Teach a small local AI model a whole topic overnight, on your own gaming PC.**

You pick a topic and a teacher model, set a spending limit, and press Start. While you sleep, the teacher writes lessons, your small model trains on them, and EasyDistill tests it before and after. In the morning you get a score showing how much it actually improved, plus side-by-side answers.

For example, I used it to teach Qwen2.5-1.5B about *Kerbal Space Program* orbital mechanics.

## Why I made this

Most fine-tuning tools are either built for ML engineers or don't tell you whether training helped at all. I wanted something where you name a topic, walk away, and come back to a clear answer.

- **No dataset needed.** The teacher plans a curriculum from your topic and writes the questions and worked answers itself.
- **Real before/after scores.** The model is graded on test questions it never trains on. A training round is only kept if the score goes up.
- **Runs on your GPU.** LoRA and QLoRA fine-tuning on NVIDIA cards, with VRAM limits so it won't crash your PC halfway through the night.
- **Spending cap.** Set a dollar limit for cloud teachers. Local teachers in LM Studio or Ollama are free.

## How it works

1. The teacher splits your topic into subtopics, like "Delta-V Budgeting Fundamentals".
2. For each subtopic, it writes questions with step-by-step answers.
3. Your small model is tested, then trained with LoRA. About 30% general chat data is mixed in so it doesn't forget how to be a normal assistant.
4. It's tested again on the same held-out questions, and only improvements are kept.
5. The finished model can be exported as a GGUF file for LM Studio or Ollama.

## Requirements

| | Minimum | Tested on |
|---|---|---|
| OS | Windows 10 or 11 | Windows 11 |
| GPU | NVIDIA with 8 GB VRAM | RTX 5070 Ti, 16 GB |
| RAM | 16 GB | 48 GB |
| Python | 3.12 | 3.12 |
| Teacher | LM Studio, Ollama, or an OpenAI-compatible API | LM Studio |

RTX 50-series cards need a PyTorch build for CUDA 12.8 or newer. The exact versions I've tested are listed in [HANDOFF.md](HANDOFF.md).

## Getting started

1. Download or clone this repo.
2. Create a Python 3.12 `.venv`, install PyTorch with CUDA, then run `pip install -r requirements.txt`. A one-click installer is coming.
3. Open LM Studio, load a model, and start its server.
4. Double-click `EasyDistill.bat` to open the app.
5. Type your topic, set the teacher address to `http://127.0.0.1:1234/v1`, choose a spending cap, and press Start.

## Status

EasyDistill is early and under active development.

Working now:
- GPU LoRA and QLoRA training with out-of-memory protection
- Topic to curriculum to question generation
- General data mixing to prevent forgetting
- New web interface with a live GPU monitor

Coming next:
- Held-out before/after scoring
- A spending cap based on real token usage
- Preference training, where the teacher picks the best of several answers
- Support for 3B and 4B models
- Importing from Ollama, LM Studio, and Hugging Face, plus GGUF export
- A one-click `setup.bat` installer

## Privacy

Everything runs on your own PC, and the app is only reachable from that machine. API keys are saved in `%LOCALAPPDATA%\EasyDistill\settings.json`, outside the project folder, so they never end up in Git. Training data, model weights, and logs are excluded by `.gitignore`.

## A note on cloud teachers

If you use a cloud API as the teacher, it's up to you to follow that provider's terms of use. Some providers don't allow their outputs to be used for training other models. Open-weight teachers like Qwen, DeepSeek, and Mistral don't have this problem.

## License

MIT. See [LICENSE](LICENSE).
