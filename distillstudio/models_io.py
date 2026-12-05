"""
Take a saved adapter and produce a model file Ollama or LM Studio can load.

Steps: merge the LoRA into the base weights, convert to GGUF, quantize, then
register the file with Ollama (Modelfile) and/or LM Studio (its import command).

GGUF cannot be trained, so export is always one-way: adapter in, model file out.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import ADAPTER_DIR, DATA_DIR, LEGACY_MANIFEST_NAME, MANIFEST_NAME

EXPORT_DIR = DATA_DIR / "exports"
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

QUANTS = ["Q4_K_M", "Q5_K_M", "Q8_0", "F16"]

# Search order for llama.cpp tools. Windows paths only, which is what this app targets.
_TOOL_ROOTS = [
    # New installs use the DistillStudio folder; the old EasyDistill folder is
    # still searched so an existing install keeps working after the rename.
    Path.home() / "DistillStudio-tools",
    Path("C:/DistillStudio-tools"),
    Path.home() / "EasyDistill-tools",
    Path("C:/EasyDistill-tools"),
]

CONVERTER = "convert_hf_to_gguf.py"

# Context window for a local teacher.
#
# This is the smallest window measured to work, not a guess. The largest prompt the
# app sends is about 1,000 tokens and the largest reply it asks for is 3,200; a real
# 14-question reply used 1,979 output tokens. At 2048 that reply was cut off
# mid-sentence, became unreadable JSON, and was thrown away; at 4096 it completed.
# Raising a reply budget above 3,200 means this has to grow with it.
TEACHER_CONTEXT_TOKENS = 4096
# The reply budget has to leave room for the prompt inside that window. A prompt is
# about 1,000 tokens at its largest, so 2,800 keeps the worst case inside 4,096 with
# headroom. The largest reply actually observed was 1,979 tokens, so this is still
# generous; asking for more than the window can hold just guarantees a truncated,
# unparseable reply.
MAX_TEACHER_REPLY_TOKENS = 2800


@dataclass
class ExportResult:
    ok: bool
    message: str
    gguf_path: str = ""
    merged_dir: str = ""
    modelfile: str = ""
    steps: list[str] = field(default_factory=list)


def find_tool(name: str) -> str:
    """
    Locate a llama.cpp executable or the converter script.

    The converter imports a sibling `conversion` package, so a copy that sits
    next to the source tree is preferred over a loose copy.
    """
    for root in _TOOL_ROOTS:
        if not root.exists():
            continue
        if name == CONVERTER:
            for nested in root.rglob(CONVERTER):
                if (nested.parent / "conversion").is_dir():
                    return str(nested)
        direct = root / name
        if direct.exists():
            return str(direct)
        for found in root.rglob(name):
            return str(found)
    found = shutil.which(name)
    return found or ""


def tools_status() -> dict:
    converter = find_tool(CONVERTER)
    quantize = find_tool("llama-quantize.exe") or find_tool("llama-quantize")
    source_root = ""
    if converter:
        source_root = str(Path(converter).parent)
    return {
        "converter": converter,
        "quantize": quantize,
        "source_root": source_root,
        "llama_cpp": bool(converter and quantize),
        "ollama": bool(shutil.which("ollama")),
        "lmstudio": bool(shutil.which("lms")) or bool(find_tool("lms.exe")),
    }


def _run(cmd: list[str], cwd: Path | None = None, env: dict | None = None, timeout: int = 3600) -> tuple[int, str]:
    full_env = dict(os.environ)
    if env:
        full_env.update(env)
    # Read bytes, not text: llama.cpp tools emit characters that cp1252 cannot
    # decode, and a decode error inside subprocess must never look like a crash.
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=full_env,
        capture_output=True,
        timeout=timeout,
    )
    output = (proc.stdout or b"").decode("utf-8", "replace") + (
        proc.stderr or b""
    ).decode("utf-8", "replace")
    return proc.returncode, output


def merge_adapter(adapter_path: str, out_dir: Path, log=None) -> Path:
    """Merge a PEFT adapter into its base model and save plain HF weights."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    log = log or (lambda _m: None)
    adapter = Path(adapter_path)
    if not (adapter / "adapter_config.json").exists():
        raise ValueError(f"No adapter_config.json in {adapter}")

    manifest_path = next(
        (adapter / name for name in (MANIFEST_NAME, LEGACY_MANIFEST_NAME) if (adapter / name).exists()),
        None,
    )
    manifest: dict = {}
    base_repo = ""
    if manifest_path is not None:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        base_repo = manifest.get("base_repo", "")
    if manifest.get("is_tiny"):
        raise ValueError(
            "This is the 'Tiny from scratch' experiment. Its starter weights are "
            "randomly generated and were never saved, so there is nothing to merge. "
            "Export a model trained from a normal pick or a Hugging Face repo instead."
        )
    if not base_repo:
        raise ValueError(
            "This adapter has no record of its base model, so it cannot be merged. "
            "Only adapters saved by DistillStudio can be exported."
        )

    log(f"Loading base model {base_repo} on the CPU for merging...")
    tokenizer = AutoTokenizer.from_pretrained(base_repo)
    model = AutoModelForCausalLM.from_pretrained(base_repo, dtype=torch.bfloat16).to("cpu")

    log("Merging the adapter into the base weights...")
    merged = PeftModel.from_pretrained(model, str(adapter))
    merged = merged.merge_and_unload()

    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"Saving merged weights to {out_dir}...")
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_dir))
    del merged, model
    return out_dir


def convert_to_gguf(merged_dir: Path, out_file: Path, log=None, outtype: str = "f16") -> Path:
    converter = find_tool(CONVERTER)
    if not converter:
        raise RuntimeError(
            "The GGUF converter was not found. DistillStudio looks in ~/DistillStudio-tools."
        )
    log = log or (lambda _m: None)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    log("Converting to GGUF...")
    code, output = _run(
        [
            sys.executable,
            converter,
            str(merged_dir),
            "--outfile",
            str(out_file),
            "--outtype",
            outtype,
        ],
        cwd=Path(converter).parent,
        env={
            "PYTHONPATH": str(Path(converter).parent),
            "PYTHONIOENCODING": "utf-8",
        },
    )
    if code != 0 or not out_file.exists():
        raise RuntimeError(f"GGUF conversion failed:\n{output[-1500:]}")
    return out_file


def quantize_gguf(gguf_path: Path, quant: str, log=None) -> Path:
    quantize = find_tool("llama-quantize.exe") or find_tool("llama-quantize")
    if not quantize:
        raise RuntimeError(
            "llama-quantize was not found. DistillStudio looks in ~/DistillStudio-tools."
        )
    if quant.upper() in {"F16", "F32", "BF16"}:
        return gguf_path
    log = log or (lambda _m: None)
    target = gguf_path.with_name(f"{gguf_path.stem}-{quant}.gguf")
    log(f"Quantizing to {quant}...")
    code, output = _run([quantize, str(gguf_path), str(target), quant])
    if code != 0 or not target.exists():
        raise RuntimeError(f"Quantization failed:\n{output[-1200:]}")
    gguf_path.unlink(missing_ok=True)
    return target


def write_modelfile(gguf_path: Path, model_name: str, system: str = "") -> Path:
    """An Ollama Modelfile pointing at the GGUF."""
    path = gguf_path.with_name("Modelfile")
    lines = [f'FROM "{gguf_path.resolve()}"']
    if system:
        lines.append(f'SYSTEM """{system}"""')
    lines.append("PARAMETER temperature 0.7")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def free_teacher_gpu(base_url: str) -> tuple[bool, str]:
    """
    Unload a local teacher so the student can have the card (§8.10).

    Only touches LM Studio on the loopback address. A cloud teacher needs nothing.
    """
    url = (base_url or "").lower()
    if "127.0.0.1" not in url and "localhost" not in url:
        return False, "This teacher is not on this PC, so there is nothing to unload."
    lms = shutil.which("lms") or find_tool("lms.exe")
    if not lms:
        return False, "LM Studio's lms command was not found, so the teacher was left loaded."
    code, output = _run([lms, "unload", "--all"], timeout=180)
    return code == 0, output[-300:]


def teacher_resident_gb(model_name: str = "") -> float:
    """
    Size of the loaded LM Studio model, in GB, from its own listing.

    Used by the run screen to show the teacher's share of the card separately
    from the student's. Returns 0 when nothing is loaded or it cannot be read.
    """
    lms = shutil.which("lms") or find_tool("lms.exe")
    if not lms:
        return 0.0
    try:
        code, output = _run([lms, "ps", "--json"], timeout=120)
    except Exception:
        return 0.0
    if code != 0:
        return 0.0
    try:
        rows = json.loads(output)
    except json.JSONDecodeError:
        return 0.0
    if isinstance(rows, dict):
        rows = rows.get("models") or rows.get("data") or []
    if not isinstance(rows, list):
        return 0.0
    short = (model_name or "").split(":")[0].lower()
    for row in rows:
        if not isinstance(row, dict):
            continue
        ident = str(row.get("modelKey") or row.get("identifier") or row.get("path") or "")
        if short and short not in ident.lower():
            continue
        size = row.get("sizeBytes") or row.get("size") or 0
        try:
            gb = float(size) / (1024**3)
        except (TypeError, ValueError):
            continue
        if gb > 0:
            return round(gb, 2)
    return 0.0


def loaded_local_models() -> list[str]:
    """Names LM Studio currently has resident. Empty list means nothing is loaded."""
    lms = shutil.which("lms") or find_tool("lms.exe")
    if not lms:
        return []
    code, output = _run([lms, "ps"], timeout=120)
    if code != 0:
        return []
    if "no models" in output.lower():
        return []
    names: list[str] = []
    for line in output.splitlines():
        text = line.strip()
        if not text:
            continue
        lower = text.lower()
        if lower.startswith(("id ", "identifier", "no models")):
            continue
        token = text.split()[0]
        # A real identifier contains a slash (owner/model) or a colon (tag).
        if "/" in token or ":" in token:
            names.append(token)
    return names


# The run screen asks for the GPU split once a second, and each ask used to spawn
# "lms ps" (about 240 ms of subprocess start-up). With several browser tabs open
# that is several subprocesses a second, all queuing for a pooled thread, which is
# what made the screen crawl. A one-second cache means at most one spawn per
# second no matter how many watchers there are.
_LMS_CACHE_LOCK = threading.Lock()
_LMS_CACHE: dict[str, tuple[float, object]] = {}
_LMS_CACHE_TTL = 1.0


def _cached(key: str, producer):
    now = time.monotonic()
    with _LMS_CACHE_LOCK:
        hit = _LMS_CACHE.get(key)
        if hit is not None and (now - hit[0]) < _LMS_CACHE_TTL:
            return hit[1]
    value = producer()
    with _LMS_CACHE_LOCK:
        _LMS_CACHE[key] = (now, value)
    return value


def loaded_local_models_cached() -> list[str]:
    """Same as loaded_local_models, but at most one `lms ps` per second."""
    return list(_cached("loaded", loaded_local_models))


def teacher_resident_gb_cached(model_name: str = "") -> float:
    """Same as teacher_resident_gb, but at most one `lms ps --json` per second."""
    return float(_cached(f"resident:{model_name}", lambda: teacher_resident_gb(model_name)))


def load_local_teacher(model_name: str) -> tuple[bool, str]:
    """
    Make sure the local teacher is resident, without stacking a second copy.

    Loading again while a model is already resident leaves several llama-server
    processes competing for the same card, which pins VRAM and makes every call
    crawl. Measured symptom: four servers, 14.7 of 15.9 GB used, a quiz request
    that never finished.

    Deliberately not `--gpu max`: with the whole card reserved the model has no
    room for its own context. 0.78 uses 7.9 GB and finishes a 962-token reply
    in 21.6 s.
    """
    lms = shutil.which("lms") or find_tool("lms.exe")
    if not lms:
        return False, "LM Studio's lms command was not found."

    resident = loaded_local_models()
    if resident:
        if model_name and any(model_name.split(":")[0] in name for name in resident):
            return True, f"{model_name} is already loaded."
        # Something else is loaded. Free the card rather than adding to it.
        _run([lms, "unload", "--all"], timeout=180)

    code, output = _run(
        [lms, "load", model_name, "--gpu", "0.78", "--context-length", str(TEACHER_CONTEXT_TOKENS), "-y"],
        timeout=600,
    )
    loaded = "loaded successfully" in output.lower()
    if not (code == 0 and loaded):
        return False, output[-300:]
    # Saying "loaded" is not the same as being ready to answer. Wait until the
    # model actually appears in the running list, otherwise the very next
    # request fails with "No models loaded".
    for _ in range(30):
        if any(model_name.split(":")[0] in name for name in loaded_local_models()):
            return True, output[-300:]
        time.sleep(1)
    return False, "The teacher reported loaded but never became ready."


def import_to_lmstudio(gguf_path: Path, repo: str = "") -> tuple[bool, str]:
    """Copy the GGUF into LM Studio's models folder under a unique name."""
    lms = shutil.which("lms") or find_tool("lms.exe")
    if not lms:
        return False, "LM Studio's lms command was not found."
    name = repo or f"distillstudio/{gguf_path.stem}"
    # --user-repo avoids the "already exists" clash and the Hugging Face guess.
    code, output = _run(
        [lms, "import", "--yes", "--copy", "--user-repo", name, str(gguf_path)],
        timeout=900,
    )
    # lms writes progress to stderr, which some shells report as an error.
    copied = "File copied to" in output or "imported" in output.lower()
    return (code == 0 and copied), output[-600:]


def ollama_create(gguf_path: Path, model_name: str) -> tuple[bool, str]:
    ollama = shutil.which("ollama")
    if not ollama:
        return False, "Ollama is not installed, so the model was not registered with it."
    modelfile = write_modelfile(gguf_path, model_name)
    code, output = _run([ollama, "create", model_name, "-f", str(modelfile)], timeout=1800)
    return code == 0, output[-600:]


def export_adapter(
    adapter_path: str,
    quant: str = "Q4_K_M",
    log=None,
    import_lmstudio: bool = True,
    create_ollama: bool = True,
) -> ExportResult:
    """Full path: merge -> GGUF -> quantize -> register."""
    log = log or (lambda _m: None)
    adapter = Path(adapter_path)
    if not adapter.is_dir():
        return ExportResult(False, f"No adapter folder at {adapter}.")
    if adapter.parent.resolve() != ADAPTER_DIR.resolve():
        return ExportResult(False, "Only adapters inside this project's data/adapters folder can be exported.")

    status = tools_status()
    if not status["llama_cpp"]:
        return ExportResult(
            False,
            "The GGUF tools are missing. Put convert_hf_to_gguf.py and llama-quantize.exe "
            "in an DistillStudio-tools folder in your user folder.",
        )

    name = adapter.name
    work = EXPORT_DIR / name
    steps: list[str] = []

    def note(message: str) -> None:
        steps.append(message)
        log(message)

    merged = work / "merged"
    try:
        merge_adapter(str(adapter), merged, log=note)
        gguf = convert_to_gguf(merged, work / f"{name}.gguf", log=note)
        gguf = quantize_gguf(gguf, quant, log=note)
        note(f"GGUF ready: {gguf.name} ({gguf.stat().st_size / (1024**2):.0f} MB)")

        notes = []
        if create_ollama:
            ok, output = ollama_create(gguf, "distillstudio-" + name.replace("_", "-"))
            notes.append("Ollama: " + ("created" if ok else output[:200]))
        if import_lmstudio:
            ok, output = import_to_lmstudio(gguf)
            notes.append("LM Studio: " + ("imported" if ok else output[:200]))
        steps.extend(notes)

        manifest = {
            "adapter": name,
            "gguf": str(gguf),
            "quant": quant,
            "size_mb": round(gguf.stat().st_size / (1024**2), 1),
            "notes": notes,
        }
        (work / "export.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        message = f"Exported {gguf.name} ({manifest['size_mb']} MB). " + " ".join(notes)
        return ExportResult(True, message, str(gguf), str(merged), str(work / "Modelfile"), steps)
    except Exception as exc:  # noqa: BLE001
        return ExportResult(False, str(exc)[:500], steps=steps)
