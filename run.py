"""Single-command launcher to run both FastAPI backend and Streamlit frontend together."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time


def main() -> None:
    python_exe = sys.executable
    env = os.environ.copy()

    print("Starting FastAPI backend on http://localhost:8000 ...")
    api_proc = subprocess.Popen(
        [python_exe, "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"],
        env=env,
    )
    time.sleep(1.5)

    print("Starting Streamlit frontend on http://localhost:8501 ...")
    ui_proc = subprocess.Popen(
        [
            python_exe,
            "-m",
            "streamlit",
            "run",
            "frontend/streamlit_app.py",
            "--server.fileWatcherType",
            "none",
        ],
        env=env,
    )

    try:
        ui_proc.wait()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        for proc in (ui_proc, api_proc):
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=5)


if __name__ == "__main__":
    main()
