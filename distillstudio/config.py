"""
DistillStudio configuration and paths.

Everything the app writes lives under the project folder, except the settings
file (which holds your API key) and the Hugging Face cache (model downloads),
both of which live in %LOCALAPPDATA% so they are never inside a folder you
might share or commit.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

APP_NAME = "DistillStudio"

# Adapter manifest filename. New saves use the new name; existing adapters keep
# the old one, so every lookup checks both. Do not rename files on disk.
MANIFEST_NAME = "distillstudio_manifest.json"
LEGACY_MANIFEST_NAME = "easydistill_manifest.json"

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
# New installs use the DistillStudio folder. An existing DistillStudio folder is
# still read, so nobody loses their saved settings on the rename.
_APPDATA_ROOT = Path(os.environ.get("LOCALAPPDATA", Path.home()))
LOCAL_APP_DIR = _APPDATA_ROOT / APP_NAME
LEGACY_APP_DIR = _APPDATA_ROOT / "DistillStudio"

# Read the old file when the new one does not exist yet.
SETTINGS_PATH = LOCAL_APP_DIR / "settings.json"
LEGACY_SETTINGS_PATH = LEGACY_APP_DIR / "settings.json"
WRITE_SETTINGS_PATH = (
    SETTINGS_PATH if SETTINGS_PATH.exists() or not LEGACY_SETTINGS_PATH.exists() else LEGACY_SETTINGS_PATH
)
LOCAL_APP_DIR.mkdir(parents=True, exist_ok=True)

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


def _read_settings_file() -> Path | None:
    """The settings file to read: the new one, else an old DistillStudio one."""
    for path in (SETTINGS_PATH, LEGACY_SETTINGS_PATH):
        if path.exists():
            return path
    return None


def load_settings() -> dict:
    """Read settings, filling in defaults for anything missing."""
    data = dict(DEFAULT_SETTINGS)
    path = _read_settings_file()
    if path is None:
        return data
    try:
        data.update(json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        # A corrupt settings file should not stop the app from starting.
        pass
    return data


def save_settings(updates: dict) -> dict:
    """
    Merge updates into settings and persist. API key never lives in code.

    Writes to whichever file is already in use, so an existing DistillStudio
    install keeps its settings in place and nothing has to be migrated.
    """
    data = load_settings()
    data.update({k: v for k, v in updates.items() if v is not None})
    target = WRITE_SETTINGS_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2), encoding="utf-8")
    # Best effort: restrict the file to the current user on Windows.
    try:
        os.chmod(target, 0o600)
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
