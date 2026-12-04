🧠 EasyDistill
Teach your small local AI a whole topic overnight (or anytime) on your own gaming PC.

Pick a topic. Pick a smart "teacher" model. Set a dollar cap. Click Start and go to bed. In the morning, EasyDistill shows you a before → after score and side-by-side answers, so you can see exactly how much smarter your little model got.

Example: teach a 1.5B model Kerbal Space Program orbital mechanics overnight, then watch it go from guessing to explaining delta-v budgets.

Why EasyDistill?
Fine-tuning tools today are either powerful but built for ML engineers, or simple but vague about whether training actually helped. EasyDistill aims for the middle:

One topic, one button. You don't need to collect a dataset. The teacher builds a curriculum from your topic and writes the lessons itself.
Proof, not vibes. Every run is graded on a held-out test set before and after training. A round is only kept if the score goes up.
Runs on your hardware. LoRA / QLoRA fine-tuning on your NVIDIA GPU, with VRAM safety built in so it doesn't crash your machine at 3 AM.
Your money, your limit. Set a hard dollar cap for cloud teachers. Local teachers cost $0.
Plays nice with your setup. Use LM Studio or Ollama as the teacher, and export the finished model back to them.
⚙️ How it works
 Your topic ──► Teacher builds a curriculum (subtopics)
                       │
                       ▼
        Teacher writes questions + step-by-step answers
                       │
                       ▼
   Student is scored BEFORE ──► LoRA training ──► Student scored AFTER
                       │
                       ▼
        Keep it only if it improved ──► Export to LM Studio / Ollama

Curriculum. The teacher breaks your topic into subtopics (for example, "Delta-V Budgeting Fundamentals").
Lessons. For each subtopic it writes questions with worked, step-by-step reasoning and a final answer.
Training. Your small model learns from those lessons with LoRA. About 30% general instruction data is mixed in, so it stays a helpful assistant instead of forgetting everything else.
Grading. A held-out test set that the model never trains on measures the real improvement.
Export. The improved model is merged, converted to GGUF, and handed to LM Studio or Ollama.

🖥️ Requirements
Minimum	Tested on
OS	Windows 10/11	Windows 11
GPU	NVIDIA, 8 GB VRAM	RTX 5070 Ti 16 GB
RAM	16 GB	48 GB
Python	3.12	3.12
Teacher	LM Studio, Ollama, or an OpenAI-compatible API	LM Studio
RTX 50-series cards need PyTorch built for CUDA 12.8 or newer. Exact verified versions are in HANDOFF.md.

🚀 Quick start
Clone or download this repo.
Set up the environment: create a .venv with Python 3.12, install PyTorch with CUDA, then pip install -r requirements.txt. (A one-click setup.bat is on the roadmap.)
Start a teacher. Open LM Studio, load a model, and start its server.
Launch by double-clicking EasyDistill.bat. The app opens at a local address that is only reachable from your PC.
Enter your topic, point the teacher address at http://127.0.0.1:1234/v1, set your cap, and hit Start.

🗺️ Roadmap
 GPU LoRA / QLoRA training with VRAM safety and an out-of-memory fallback
 Topic → curriculum → question generation (no dataset needed)
 30% general-data mix to prevent forgetting
 New web UI with a live GPU monitor
 Trustworthy before/after eval with a held-out test set
 Real token-based dollar cap
 Preference training (best-of-N answers graded by the teacher, then DPO)
 3B–4B QLoRA support
 Import from Ollama, LM Studio, and Hugging Face, plus GGUF export
 One-click setup.bat installer
 A full overnight run, documented end to end
 
🔒 Privacy & safety
Everything runs locally. The app only listens on your own PC.
API keys are stored in %LOCALAPPDATA%\EasyDistill\settings.json, outside the project folder, and are never committed.
Training data, model weights, checkpoints, and logs are excluded by .gitignore and stay on your machine.

⚖️ Using cloud teachers
If you use a cloud API as the teacher, you are responsible for following that provider's terms of use. Some providers don't allow using their outputs to train other models. Local or open-weight teachers (Qwen, DeepSeek, Mistral and others under permissive licenses) avoid this issue.

📄 License
MIT. See LICENSE.

Built with Cursor.
