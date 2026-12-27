"""Check the public terminal in an environment that holds only its own requirements.

    uv run --isolated --no-project --python 3.11 \
        --with-requirements dashboard/requirements.txt python scripts/smoke_dashboard.py

Opens every page twice, starts the real server, and compares size, memory and speed with
the targets in docs/DEPLOYMENT.md.
"""

import importlib.util
import os
import resource
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parents[1]
MAX_MEMORY_MB = 500
MAX_ARTIFACTS_MB = 100
MAX_PAGE_SECONDS = 2.0  # once cached
ABSENT = ("latentalpha", "lightgbm", "deap", "shap", "sklearn", "httpx", "yfinance")


def fail(message: str) -> None:
    raise SystemExit(f"FAIL {message}")


def open_every_page() -> float:
    from streamlit.testing.v1 import AppTest

    views = sorted(p.stem for p in (ROOT / "dashboard/views").glob("*.py"))
    slowest = 0.0
    for attempt in ("first", "cached"):
        app = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=60).run()
        for view in views:
            started = time.perf_counter()
            app.switch_page(f"views/{view}.py").run()
            seconds = time.perf_counter() - started
            if app.exception or app.error or not app.title:
                fail(f"{view}: {[e.value for e in (*app.exception, *app.error)]}")
            print(f"{attempt:6} {view:12} {seconds:.2f} s")
            if attempt == "cached":
                slowest = max(slowest, seconds)
    return slowest


def start_server() -> float:
    """Seconds until the server reports that it is healthy and serves its page."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [sys.executable, "-m", "streamlit", "run", "dashboard/app.py"]
    options = ["--server.headless=true", f"--server.port={port}", "--server.address=127.0.0.1"]
    started = time.perf_counter()
    server = subprocess.Popen([*command, *options], cwd=ROOT)
    try:
        for path in ("_stcore/health", ""):
            while True:
                try:
                    url = f"http://127.0.0.1:{port}/{path}"
                    with urllib.request.urlopen(url, timeout=5) as response:
                        response.read()
                    break
                except OSError:
                    if server.poll() is not None or time.perf_counter() - started > 60:
                        fail("the server did not start")
                    time.sleep(0.1)
        return time.perf_counter() - started
    finally:
        server.terminate()
        server.wait(10)


def main() -> None:
    if found := [name for name in ABSENT if importlib.util.find_spec(name)]:
        fail(f"this environment is not the public one: it has {found}")
    # The public server has no stock-level files, whatever this computer holds.
    os.environ["LATENTALPHA_STOCK_FILES"] = str(ROOT / "none")
    published = sum(p.stat().st_size for p in (ROOT / "artifacts").rglob("*") if p.is_file())
    slowest = open_every_page()
    memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    ready = start_server()
    print(
        f"artifacts {published / 1e6:.1f} MB, peak memory {memory:.0f} MB, "
        f"slowest cached page {slowest:.2f} s, server ready in {ready:.1f} s"
    )
    if published > MAX_ARTIFACTS_MB * 1e6:
        fail(f"artifacts exceed {MAX_ARTIFACTS_MB} MB")
    if memory > MAX_MEMORY_MB:
        fail(f"memory exceeds {MAX_MEMORY_MB} MB")
    if slowest > MAX_PAGE_SECONDS:
        fail(f"a cached page took longer than {MAX_PAGE_SECONDS} s")
    print("OK")


if __name__ == "__main__":
    main()
