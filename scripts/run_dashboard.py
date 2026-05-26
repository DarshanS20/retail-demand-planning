from __future__ import annotations

import subprocess
import sys
import argparse
import os
from pathlib import Path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Streamlit Demand Risk dashboard.")
    parser.add_argument("--csv-only", action="store_true", help="Disable FastAPI loading and read dashboard CSV artifacts directly.")
    parser.add_argument("--api-base-url", default=None, help="FastAPI base URL to use instead of CSV-only mode.")
    parser.add_argument("--port", default="8501", help="Streamlit port.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    app_path = project_root / "dashboard" / "app.py"
    env = os.environ.copy()
    if args.csv_only:
        env.pop("API_BASE_URL", None)
    if args.api_base_url:
        env["API_BASE_URL"] = args.api_base_url
    env["PYTHONPATH"] = str(project_root)

    raise SystemExit(
        subprocess.call(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(app_path),
                f"--server.port={args.port}",
            ],
            cwd=project_root,
            env=env,
        )
    )
