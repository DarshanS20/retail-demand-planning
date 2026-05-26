from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Demand Risk FastAPI app locally.")
    parser.add_argument("--host", default="127.0.0.1", help="API host.")
    parser.add_argument("--port", default="8000", help="API port.")
    parser.add_argument("--reload", action="store_true", help="Enable uvicorn reload.")
    parser.add_argument("--ensure-db-loaded", action="store_true", help="Load local Postgres from artifacts if no forecast run is present.")
    parser.add_argument("--force-db-load", action="store_true", help="Reload local Postgres from artifacts before starting the API.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(project_root)
    env.setdefault("DATABASE_URL", "postgresql://demand_user:demand_pass@localhost:5432/demand_risk")
    env.setdefault("MLFLOW_TRACKING_URI", "http://localhost:5050")
    env.setdefault("OLLAMA_URL", "http://localhost:11434")
    env.setdefault("OLLAMA_MODEL", "qwen2.5:3b")
    env.setdefault("OLLAMA_ENABLED", "true")

    if args.ensure_db_loaded or args.force_db_load:
        from scripts.bootstrap_local_db import bootstrap

        bootstrap(force=args.force_db_load, log_mlflow=False)

    command = [
        sys.executable,
        "-m",
        "uvicorn",
        "src.api.main:app",
        "--host",
        args.host,
        "--port",
        str(args.port),
    ]
    if args.reload:
        command.append("--reload")

    raise SystemExit(subprocess.call(command, cwd=project_root, env=env))
