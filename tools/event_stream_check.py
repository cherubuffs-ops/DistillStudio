"""
Check that the live event stream cannot starve the server.

The bug this guards: /api/events was a sync generator looping `while True` with
time.sleep(1). Starlette runs a sync generator one next() at a time in the AnyIO
thread pool, and time.sleep holds that pooled thread. The generator never ended,
so every abandoned tab, reload, or closed window parked one thread permanently.

Measured on this machine before the fix, with 40 streams held open (the pool size):
  - 40 threads parked in events.<locals>.stream
  - "/" took 8,630 ms instead of about 15 ms
  - the whole GUI stopped responding, which is the "hanging in the GUI" report.

After the fix, with 70 streams held open:
  - /api/settings settled to 4-22 ms
  - threads drained back to baseline after the clients disconnected

Run:  .venv\\Scripts\\python.exe tools\\event_stream_check.py

Needs a running server on 127.0.0.1:7861, so it is not in run_all_tests.py.
"""

from __future__ import annotations

import inspect
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PASS, FAIL = "[ok]", "[FAIL]"
failures = 0
STREAMS = 70


def check(label: str, condition: bool, detail: str = "") -> None:
    global failures
    if condition:
        print(f"{PASS} {label}" + (f"  ({detail})" if detail else ""))
    else:
        failures += 1
        print(f"{FAIL} {label}" + (f"  ({detail})" if detail else ""))


def _get(path: str, timeout: float = 8.0) -> tuple[int, int]:
    start = time.time()
    with urllib.request.urlopen(f"http://127.0.0.1:7861{path}", timeout=timeout) as r:
        body = r.read()
        return r.status, int((time.time() - start) * 1000)


def hold_streams(count: int, stop: threading.Event, opened: list) -> list[threading.Thread]:
    import http.client

    def hold() -> None:
        try:
            conn = http.client.HTTPConnection("127.0.0.1", 7861, timeout=30)
            conn.request("GET", "/api/events")
            response = conn.getresponse()
            opened.append(conn)
            while not stop.is_set():
                if not response.fp.readline():
                    break
        except Exception:
            pass

    threads = [threading.Thread(target=hold, daemon=True) for _ in range(count)]
    for t in threads:
        t.start()
    return threads


def main() -> int:
    print("=" * 62)
    print(" DistillStudio - live event stream")
    print("=" * 62)

    source = (ROOT / "server" / "main.py").read_text(encoding="utf-8")

    # Inspect the real code, not the prose. The docstring explains the old bug and
    # therefore contains the words "time.sleep", so a plain text search would fail
    # on the documentation rather than on anything that runs. This parses the
    # module and reads only the function body.
    import ast

    tree = ast.parse(source)
    events_fn = None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "events":
            events_fn = node
            break
    check("the events endpoint exists", events_fn is not None, "main.py")
    if events_fn is not None:
        # Drop the docstring, then dump the real statements.
        body = [
            n for n in events_fn.body
            if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
                    and isinstance(n.value.value, str))
        ]
        events_code = "\n".join(ast.dump(n) for n in body)
        raw_code = "\n".join(ast.unparse(n) for n in body)
    else:
        events_code = raw_code = ""

    check(
        "the stream does not call time.sleep",
        "time.sleep" not in raw_code,
        "time.sleep blocks a pooled thread",
    )
    check("the stream is async", "async def stream()" in raw_code, "a sync generator is the bug")
    check(
        "the stream sleeps without holding a thread",
        "asyncio.sleep" in raw_code,
        "asyncio.sleep",
    )
    check(
        "the stream stops when the client leaves",
        "is_disconnected" in raw_code,
        "so streams cannot accumulate",
    )
    check(
        "blocking telemetry is not run on the event loop",
        "run_in_threadpool" in raw_code,
        "NVML, runs.latest and lms ps are all blocking",
    )

    # ---- the subprocess cache --------------------------------------------
    io_src = (ROOT / "distillstudio" / "models_io.py").read_text(encoding="utf-8")
    check("lms ps is cached", "def loaded_local_models_cached" in io_src, "models_io.py")
    check("the resident-model lookup is cached",
          "def teacher_resident_gb_cached" in io_src, "models_io.py")
    gpu_src = (ROOT / "distillstudio" / "gpu.py").read_text(encoding="utf-8")
    check("vram_split uses the cached lookups",
          "loaded_local_models_cached" in gpu_src and "teacher_resident_gb_cached" in gpu_src,
          "gpu.py")

    # ---- live behaviour, if a server is running --------------------------
    try:
        status, baseline = _get("/api/settings")
    except Exception as exc:  # noqa: BLE001
        print()
        print(f"SKIP live checks: no server on 127.0.0.1:7861 ({exc})")
        print()
        return 1 if failures else 0

    check("the server answers before the test", status == 200, f"{baseline} ms")

    stop = threading.Event()
    opened: list = []
    print()
    print(f"  holding {STREAMS} event streams open...")
    hold_streams(STREAMS, stop, opened)
    time.sleep(3)

    latencies = []
    for _ in range(6):
        try:
            _, ms = _get("/api/settings", timeout=8)
        except Exception:
            ms = 99999
        latencies.append(ms)
    worst = max(latencies)
    stopped = [ms for ms in latencies if ms < 90000]

    print(f"  latencies: {latencies}")
    check("every request under load still answered", len(stopped) == len(latencies),
          f"{len(latencies) - len(stopped)} timed out")
    check(
        "the server stays responsive with many streams open",
        worst < 3000,
        f"worst {worst} ms (was 8,630 ms before the fix)",
    )

    last = latencies[-1]
    check("latency does not keep climbing", last < 500, f"last {last} ms")

    try:
        _, root_ms = _get("/", timeout=10)
    except Exception:
        root_ms = 99999
    check("the page itself still loads", root_ms < 3000, f"/ in {root_ms} ms")

    stop.set()
    for conn in opened:
        try:
            conn.close()
        except Exception:
            pass

    print()
    if failures:
        print(f"{failures} check(s) failed.")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
