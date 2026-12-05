"""
Keep a record of every distillation run so a morning result can be reopened.

Each run is one folder under data/runs/<id> with a run.json. The index file is
just a fast list for the history screen; the folder is the source of truth.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from .config import DATA_DIR

RUNS_DIR = DATA_DIR / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)
INDEX_PATH = RUNS_DIR / "index.json"

STATUSES = ("queued", "running", "done", "failed", "stopped")


def new_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]


def run_dir(run_id: str) -> Path:
    folder = RUNS_DIR / run_id
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save(record: dict) -> None:
    """Write one run and refresh the index."""
    run_id = record.get("id") or new_id()
    record["id"] = run_id
    record["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    path = run_dir(run_id) / "run.json"
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    _update_index(record)


def _update_index(record: dict) -> None:
    rows = [r for r in _read_index() if r.get("id") != record.get("id")]
    rows.append(
        {
            "id": record.get("id"),
            "topic": record.get("topic", ""),
            "student": record.get("student", ""),
            "status": record.get("status", ""),
            "before": record.get("before"),
            "after": record.get("after"),
            "general": record.get("general"),
            "kept": record.get("kept"),
            "spent_usd": record.get("spent_usd", 0),
            "minutes": record.get("minutes"),
            "started": record.get("started", ""),
            "updated": record.get("updated", ""),
        }
    )
    rows.sort(key=lambda r: r.get("started") or "", reverse=True)
    INDEX_PATH.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def _read_index() -> list[dict]:
    if not INDEX_PATH.exists():
        return []
    try:
        data = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def listing() -> list[dict]:
    return _read_index()


def load(run_id: str) -> dict | None:
    path = RUNS_DIR / run_id / "run.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def latest() -> dict | None:
    rows = _read_index()
    if not rows:
        return None
    return load(rows[0]["id"])


def reconcile() -> int:
    """
    Mark runs left as running by a previous process as stopped.

    Called once at startup. Without this a crash leaves the screen showing a
    run that will never move, and the Start button refuses to work because the
    app believes something is still going.
    """
    fixed = 0
    for row in _read_index():
        if row.get("status") != "running":
            continue
        record = load(row["id"])
        if not record:
            row["status"] = "stopped"
            fixed += 1
            continue
        record["status"] = "stopped"
        record["message"] = "The app closed before this run finished. What it saved is kept."
        record["error"] = "Interrupted: the app was closed or crashed during this run."
        _update_index(record)
        try:
            (RUNS_DIR / record["id"] / "run.json").write_text(
                json.dumps(record, indent=2), encoding="utf-8"
            )
        except Exception:
            pass
        fixed += 1
    return fixed


def delete(run_id: str) -> bool:
    """
    Remove a run completely: the index row and the folder on disk.

    The folder used to be left behind on purpose, which meant anything still
    holding that record could write it back and the deleted run would reappear
    in the history a moment later. A delete the user asked for has to stay
    deleted, so the folder goes too.
    """
    import shutil

    rows = [r for r in _read_index() if r.get("id") != run_id]
    INDEX_PATH.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    folder = RUNS_DIR / run_id
    if folder.exists():
        shutil.rmtree(folder, ignore_errors=True)
    return True
