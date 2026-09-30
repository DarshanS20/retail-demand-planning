# Local Runbook

This repo supports two execution modes:

- **Local mode** for development when Docker Desktop is unavailable or too heavy.
- **Docker mode** for the shippable product.

The forecasting notebooks remain the upstream artifact producers in both modes.

## 1. Local Dashboard Only

This is the lightest path. It reads generated dashboard CSVs directly from:

```text
artifacts/m5_demand_planning/dashboard/
```

Run:

```bash
cd /Users/darshan/Documents/Projects/retail-demand-planning
conda activate demand-risk
make local-dashboard
```

Open:

```text
http://localhost:8501
```

This mode does not require Docker, Postgres, FastAPI, MLflow, or Ollama.

## 2. Full Local App With Postgres + LLM (no Docker)

Use this when you want the API, Postgres-backed serving layer, LLM analyst, and dashboard.

The LLM analyst uses LangChain 1.x agents. This repo is tested locally with Python 3.11.

**One-time setup:**

```bash
# If the env does not exist yet:
conda create -n demand-risk python=3.11

conda activate demand-risk
python3 --version  # should be Python 3.11.x
python3 -m pip install -r requirements-artifacts.txt -r requirements-dashboard.txt

brew install postgresql@16 ollama
brew services start postgresql@16

# Create local DB and user
createuser demand_user
createdb demand_risk -O demand_user
psql -d demand_risk -c "ALTER USER demand_user WITH PASSWORD 'demand_pass';"

# Pull the LLM model
ollama pull qwen2.5:7b
```

The analyst code uses LangChain v1 primitives such as `langchain.agents.create_agent` and `ToolStrategy`. If local analyst requests fail with an import error for `create_agent`, the conda environment is still on an older LangChain release; rerun the `pip install` command above.

**Every time you want to run:**

Terminal 1 — Ollama (LLM):
```bash
ollama serve
```

Terminal 2 — FastAPI (loads DB if empty, enables LLM automatically):
```bash
conda activate demand-risk
make local-api
```

Terminal 3 — Dashboard (connected to API + LLM analyst):
```bash
conda activate demand-risk
API_BASE_URL=http://localhost:8000 python scripts/run_dashboard.py --api-base-url http://localhost:8000
```

Open:

```text
Dashboard: http://localhost:8501
API docs:  http://localhost:8000/docs
```

> `make local-api` automatically sets `OLLAMA_ENABLED=true`, `OLLAMA_URL`, and `OLLAMA_MODEL` — no manual exports needed.

**Force-reload the DB** (after re-running notebooks or schema changes):

```bash
make local-load
```

**LangSmith tracing** (optional):

```bash
export LANGCHAIN_TRACING_V2=true
export LANGCHAIN_PROJECT=demand-risk-analyst
export LANGCHAIN_API_KEY=your_langsmith_key
```

## 4. Docker Product Path

Docker remains the shippable product path. Run it from the repo root:

```bash
docker compose up --build -d
```

The first launch automatically pulls the configured Ollama model and loads the
serving database when it is empty. To force a database refresh after
regenerating artifacts, run:

```bash
docker compose run --rm artifact_loader python scripts/bootstrap_local_db.py --force --with-mlflow
```

Open:

```text
Dashboard: http://localhost:8501
API docs:  http://localhost:8000/docs
MLflow:    http://localhost:5050
```

Stop:

```bash
docker compose down
```

## 5. Recommended Workflow

Use this day to day:

```bash
make local-dashboard
```

Use this when developing API, database, or LLM features:

```bash
ollama serve                  # terminal 1
make local-app                # terminal 2
```

Use Docker only when validating the shippable stack.
