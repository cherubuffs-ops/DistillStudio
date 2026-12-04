# EasyDistill

One-click Windows app that lets a smart AI teach your small local model overnight on your gaming PC. Pick a topic, paste an API key (or use a local model), set a $ cap, and wake up to a before/after score. LoRA fine-tuning on your NVIDIA GPU, with Ollama and LM Studio import/export. Built with Cursor.

## Run it

Double-click `EasyDistill.bat` in this folder. The window that opens is the app, and the browser goes to `http://127.0.0.1:7860`. That address is only on this PC.

The launcher expects a `.venv` folder with Python 3.12. Python packages are listed in `requirements.txt`. PyTorch with CUDA is installed separately from that list. `HANDOFF.md` records the versions that were actually verified on a working machine.

## What is in this repo

The code here is the local trainer:

- Import PDF, TXT, and EPUB files, or download public-domain books.
- Fine-tune a small model on your NVIDIA GPU (the default is Qwen2.5-1.5B with LoRA).
- Chat with a saved adapter.
- Keep the coach API key in `%LOCALAPPDATA%\EasyDistill\settings.json`, outside this folder.

Your books, extracted text, training sets, model weights, checkpoints, virtual environments, and logs are not source code. `.gitignore` excludes them, so they stay on your machine.

A dollar spending cap, and import/export for Ollama and LM Studio, are part of the product direction. They are not finished in this tree. `HANDOFF.md` is the build log: what works, what does not, and what not to undo.

## License

MIT. See [LICENSE](LICENSE).
