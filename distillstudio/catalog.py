"""
Find the trainable Hugging Face model behind an installed GGUF.

GGUF files cannot be trained directly: they are quantized inference files. To
teach a model that is already on this PC, DistillStudio trains the matching
original weights from Hugging Face, then exports a new GGUF when it is done.

The mapping is a table, not a guess. Every entry here is a model this project
has identified by its architecture and name. When nothing matches, the app says
so plainly instead of silently training something unrelated.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

# name fragment -> (hugging face repo, approximate billions of parameters)
# Only models that fit a 16 GB card belong here; anything larger is refused by
# size before the name is even considered.
_BY_NAME: list[tuple[str, str, float]] = [
    ("qwen3.5-9b", "Qwen/Qwen3.5-9B-Instruct", 9.0),
    ("qwen3-8b", "Qwen/Qwen3-8B", 8.0),
    ("qwen3-4b", "Qwen/Qwen3-4B-Instruct-2507", 4.0),
    ("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", 1.5),
    ("qwen2.5-3b", "Qwen/Qwen2.5-3B-Instruct", 3.0),
    ("qwen2.5-7b", "Qwen/Qwen2.5-7B-Instruct", 7.0),
    ("qwen2-5-1-5b", "Qwen/Qwen2.5-1.5B-Instruct", 1.5),
    ("qwen2-5-3b", "Qwen/Qwen2.5-3B-Instruct", 3.0),
    ("tinyllama-1.1b", "TinyLlama/TinyLlama-1.1B-Chat-v1.0", 1.1),
    ("gemma-3-1b", "google/gemma-3-1b-it", 1.0),
    ("llama-3.2-1b", "meta-llama/Llama-3.2-1B-Instruct", 1.0),
    ("llama-3.2-3b", "meta-llama/Llama-3.2-3B-Instruct", 3.0),
    ("phi-3-mini", "microsoft/Phi-3-mini-4k-instruct", 3.8),
    ("phi-4-mini", "microsoft/Phi-4-mini-instruct", 3.8),
    ("mistral-7b", "mistralai/Mistral-7B-Instruct-v0.3", 7.0),
    # 4B class: the largest that fits this card comfortably.
    ("gemma-3-4b", "google/gemma-3-4b-it", 4.0),
    ("gemma3-4b", "google/gemma-3-4b-it", 4.0),
    ("hermes-3-llama-3.2-3b", "NousResearch/Hermes-3-Llama-3.2-3B", 3.0),
    ("smollm2-1.7b", "HuggingFaceTB/SmolLM2-1.7B-Instruct", 1.7),
    ("smollm2-360m", "HuggingFaceTB/SmolLM2-360M-Instruct", 0.36),
]

# architecture -> [(billions, repo)], used only when the name gives nothing away.
# Only sizes that fit a 16 GB card are listed.
_BY_ARCH: dict[str, list[tuple[float, str]]] = {
    "qwen2": [
        (0.5, "Qwen/Qwen2-0.5B-Instruct"),
        (1.5, "Qwen/Qwen2.5-1.5B-Instruct"),
        (3.0, "Qwen/Qwen2.5-3B-Instruct"),
    ],
    "llama": [(1.1, "TinyLlama/TinyLlama-1.1B-Chat-v1.0"), (3.2, "meta-llama/Llama-3.2-3B-Instruct")],
    "gemma3": [(1.0, "google/gemma-3-1b-it")],
}

# Above this, a 16 GB card cannot train it even in 4-bit.
MAX_TRAINABLE_B = 4.5


@dataclass
class InstalledModel:
    name: str
    source: str          # "lmstudio" | "ollama"
    params_b: float = 0.0
    architecture: str = ""
    size_gb: float = 0.0
    repo: str = ""       # trainable Hugging Face repo, when known
    note: str = ""

    @property
    def trainable(self) -> bool:
        return bool(self.repo) and 0 < self.params_b <= MAX_TRAINABLE_B


@dataclass
class Inventory:
    models: list[InstalledModel] = field(default_factory=list)
    sources: dict[str, str] = field(default_factory=dict)

    def trainable(self) -> list[InstalledModel]:
        return [m for m in self.models if m.trainable]

    def too_big(self) -> list[InstalledModel]:
        return [m for m in self.models if m.params_b > MAX_TRAINABLE_B]


def _params_from_string(text: str) -> float:
    """'3.1B' -> 3.1, '720M' -> 0.72, '' -> 0."""
    cleaned = (text or "").strip().upper().replace(" ", "")
    if not cleaned:
        return 0.0
    multiplier = 1.0
    if cleaned.endswith("B"):
        cleaned = cleaned[:-1]
    elif cleaned.endswith("M"):
        cleaned, multiplier = cleaned[:-1], 0.001
    try:
        return round(float(cleaned) * multiplier, 2)
    except ValueError:
        return 0.0


def map_to_repo(name: str, architecture: str = "", params_b: float = 0.0) -> tuple[str, str]:
    """
    Return (repo, note). repo is "" when there is no honest match.

    The size check comes first. A model that cannot fit is not a student whatever
    its name matches, and saying "matched by name" for an 8B model would be a
    misleading reason to give someone.

    The note always explains what happened, so the screen can be truthful.
    """
    if params_b > MAX_TRAINABLE_B:
        return "", (
            f"{params_b:.1f}B parameters is larger than a 16 GB card can fine-tune. "
            "Use it as a teacher instead."
        )

    lowered = (name or "").lower()
    for fragment, repo, _size in _BY_NAME:
        if fragment in lowered:
            return repo, f"Matched by name: {fragment}."

    arch = (architecture or "").lower()
    if arch in _BY_ARCH and params_b > 0:
        closest = min(_BY_ARCH[arch], key=lambda pair: abs(pair[0] - params_b))
        if abs(closest[0] - params_b) <= 0.6:
            return closest[1], f"Matched by architecture {arch} at about {params_b:.1f}B."

    if arch:
        return "", (
            f"This is a {params_b:.1f}B {arch} file. Its original training weights were "
            "not found, and guessing would train the wrong model."
        )
    return "", "The model name did not match any known trainable model."


def scan_lmstudio() -> tuple[list[InstalledModel], str]:
    """Read LM Studio's installed models with its own JSON listing."""
    lms = shutil.which("lms") or str(Path.home() / ".lmstudio" / "bin" / "lms.exe")
    if not Path(lms).exists():
        return [], "LM Studio is not installed."
    try:
        proc = subprocess.run([lms, "ls", "--json"], capture_output=True, timeout=90)
    except Exception as exc:  # noqa: BLE001
        return [], f"Could not list LM Studio models: {exc}"
    if proc.returncode != 0:
        return [], "LM Studio did not answer."
    try:
        rows = json.loads((proc.stdout or b"").decode("utf-8", "replace"))
    except json.JSONDecodeError:
        return [], "LM Studio returned data that could not be read."

    found: list[InstalledModel] = []
    for row in rows:
        if row.get("type") != "llm":
            continue
        name = row.get("modelKey") or row.get("displayName") or ""
        params = _params_from_string(row.get("paramsString", ""))
        arch = row.get("architecture", "")
        repo, note = map_to_repo(name, arch, params)
        found.append(
            InstalledModel(
                name=name,
                source="lmstudio",
                params_b=params,
                architecture=arch,
                size_gb=round(float(row.get("sizeBytes", 0)) / (1024**3), 2),
                repo=repo,
                note=note,
            )
        )
    return found, ""


def scan_ollama() -> tuple[list[InstalledModel], str]:
    """Read Ollama's installed models, if Ollama is present."""
    ollama = shutil.which("ollama")
    if not ollama:
        return [], "Ollama is not installed."
    try:
        proc = subprocess.run([ollama, "list"], capture_output=True, timeout=60)
    except Exception as exc:  # noqa: BLE001
        return [], f"Could not list Ollama models: {exc}"
    if proc.returncode != 0:
        return [], "Ollama did not answer."
    text = (proc.stdout or b"").decode("utf-8", "replace")
    found: list[InstalledModel] = []
    for line in text.splitlines()[1:]:
        parts = line.split()
        if not parts or parts[0].upper() == "NAME":
            continue
        name = parts[0]
        size_gb = 0.0
        for index, token in enumerate(parts):
            if token.lower() in {"gb", "mb"} and index > 0:
                try:
                    size_gb = float(parts[index - 1]) * (1 if token.lower() == "gb" else 0.001)
                except ValueError:
                    pass
        params = _params_from_string(
            next((p for p in parts if p.lower().endswith(("b", "m")) and p[0].isdigit()), "")
        )
        repo, note = map_to_repo(name, "", params)
        found.append(
            InstalledModel(
                name=name,
                source="ollama",
                params_b=params,
                size_gb=round(size_gb, 2),
                repo=repo,
                note=note,
            )
        )
    return found, ""


def scan_all() -> Inventory:
    inventory = Inventory()
    for scanner, label in ((scan_lmstudio, "lmstudio"), (scan_ollama, "ollama")):
        models, problem = scanner()
        inventory.sources[label] = problem or f"{len(models)} models"
        inventory.models.extend(models)
    inventory.models.sort(key=lambda m: (not m.trainable, m.params_b or 99))
    return inventory


def repo_is_cached(repo: str) -> bool:
    """True when Hugging Face already has this model downloaded."""
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    folder = hub / ("models--" + repo.replace("/", "--"))
    return folder.is_dir()
