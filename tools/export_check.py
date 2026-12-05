"""
Export a saved adapter to GGUF and confirm the file is a real model.

Run:  .venv\\Scripts\\python.exe tools\\export_check.py [adapter-name]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from distillstudio import model, models_io  # noqa: E402


def main() -> int:
    status = models_io.tools_status()
    print("tools:", status)
    if not status["llama_cpp"]:
        print("FAIL: GGUF tools missing")
        return 1

    adapters = model.list_adapters()
    if not adapters:
        print("FAIL: no adapters")
        return 1
    wanted = sys.argv[1] if len(sys.argv) > 1 else adapters[0]["name"]
    chosen = next((a for a in adapters if a["name"] == wanted), None)
    if chosen is None:
        print(f"FAIL: no adapter named {wanted}")
        print("available:", [a["name"] for a in adapters])
        return 1

    print(f"exporting {chosen['name']} (base {chosen.get('base_repo')})", flush=True)
    result = models_io.export_adapter(
        chosen["path"],
        quant="Q4_K_M",
        log=lambda m: print("  " + m, flush=True),
        import_lmstudio=True,
        create_ollama=True,
    )
    print(result.message)
    if not result.ok:
        print("FAIL")
        return 1

    path = Path(result.gguf_path)
    print(f"file: {path}")
    print(f"size_mb: {path.stat().st_size / (1024**2):.1f}")

    from gguf import GGUFReader

    reader = GGUFReader(str(path))
    architecture = ""
    for field in reader.fields.values():
        if field.name == "general.architecture":
            raw = field.parts[field.data[0]]
            architecture = bytes(raw).decode("utf-8", "ignore")
            break
    tensors = len(reader.tensors)
    print(f"architecture: {architecture}")
    print(f"tensors: {tensors}")
    ok = architecture.startswith("qwen2") and tensors > 100
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
