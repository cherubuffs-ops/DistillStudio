"""
EasyDistill configuration and paths.

Everything the app writes lives under the project folder, except the settings
file (which holds your API key) and the Hugging Face cache (model downloads),
both of which live in %LOCALAPPDATA% so they are never inside a folder you
might share or commit.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

APP_NAME = "EasyDistill"

# --- Project folders -------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
LIBRARY_DIR = DATA_DIR / "library"       # extracted text + metadata per book
ADAPTER_DIR = DATA_DIR / "adapters"      # saved LoRA adapters
RUN_DIR = DATA_DIR / "runs"              # training checkpoints / logs
TINY_DIR = DATA_DIR / "tiny"             # from-scratch models

for _d in (DATA_DIR, LIBRARY_DIR, ADAPTER_DIR, RUN_DIR, TINY_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Where evaluation test sets and score history live.
EVAL_DIR = DATA_DIR / "eval"
EVAL_DIR.mkdir(parents=True, exist_ok=True)

# --- User-level folders (outside the project) ------------------------------
LOCAL_APP_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / APP_NAME
LOCAL_APP_DIR.mkdir(parents=True, exist_ok=True)
SETTINGS_PATH = LOCAL_APP_DIR / "settings.json"

DEFAULT_SETTINGS: dict = {
    "coach_base_url": "http://localhost:1234/v1",
    "coach_model": "",
    "coach_api_key": "",
    "last_model": "Qwen2.5-1.5B-Instruct",
    "hf_token": "",
    # USD per 1 million tokens. Edit these in the settings file. Local models stay free.
    "price_table": {
        "gpt-4o-mini": {"prompt": 0.15, "completion": 0.60},
        "gpt-4o": {"prompt": 2.50, "completion": 10.00},
        "gpt-4.1-mini": {"prompt": 0.40, "completion": 1.60},
        "claude-3-5-haiku": {"prompt": 0.80, "completion": 4.00},
        "local": {"prompt": 0.0, "completion": 0.0},
    },
}


def load_settings() -> dict:
    """Read settings, filling in defaults for anything missing."""
    data = dict(DEFAULT_SETTINGS)
    if SETTINGS_PATH.exists():
        try:
            data.update(json.loads(SETTINGS_PATH.read_text(encoding="utf-8")))
        except Exception:
            # A corrupt settings file should not stop the app from starting.
            pass
    return data


def save_settings(updates: dict) -> dict:
    """Merge updates into settings and persist. API key never lives in code."""
    data = load_settings()
    data.update({k: v for k, v in updates.items() if v is not None})
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    # Best effort: restrict the file to the current user on Windows.
    try:
        os.chmod(SETTINGS_PATH, 0o600)
    except Exception:
        pass
    return data


# --- Model catalogue -------------------------------------------------------
MODELS = {
    "Qwen2.5-1.5B-Instruct": {
        "repo": "Qwen/Qwen2.5-1.5B-Instruct",
        "params_b": 1.5,
        "qlora": False,
        "note": "Default. Fits comfortably in 16 GB, trains fast.",
    },
    "Qwen2.5-3B-Instruct": {
        "repo": "Qwen/Qwen2.5-3B-Instruct",
        "params_b": 3.0,
        "qlora": True,
        "note": "Bigger brain. Automatically uses 4-bit QLoRA to fit in 16 GB.",
    },
    "Custom Hugging Face model": {
        "repo": "",
        "params_b": None,
        "qlora": None,  # decided from the model size at load time
        "note": "Any causal-LM repo id, e.g. meta-llama/Llama-3.2-1B-Instruct.",
    },
    "Tiny from scratch (~50M)": {
        "repo": "__tiny__",
        "params_b": 0.05,
        "qlora": False,
        "note": "For fun. Trains a small model on your library from scratch.",
    },
}

DEFAULT_MODEL = "Qwen2.5-1.5B-Instruct"

# --- Training defaults -----------------------------------------------------
MAX_SEQ_LEN = 1024
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

# Batch sizes to probe, largest first. The tuner stops at the first that fits.
BATCH_CANDIDATES = [16, 12, 8, 6, 4, 2, 1]
