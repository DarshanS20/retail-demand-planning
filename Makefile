PYTHON ?= python3
STREAMLIT_PORT ?= 8501
API_PORT ?= 8000
MLFLOW_PORT ?= 5050
OLLAMA_MODEL ?= qwen2.5:3b
DATABASE_URL ?= postgresql://demand_user:demand_pass@localhost:5432/demand_risk
MLFLOW_TRACKING_URI ?= http://localhost:$(MLFLOW_PORT)

.PHONY: help local-dashboard local-dashboard-api local-api local-api-loaded local-bootstrap local-load local-mlflow local-test docker-up docker-build docker-load docker-reload docker-llm docker-down docker-logs

help:
	@echo "Local, no Docker:"
	@echo "  Set PYTHON to a Python 3.10+ interpreter for API/LLM work, for example: make PYTHON=python3.11 local-api-loaded"
	@echo "  make local-dashboard      Run Streamlit directly from CSV artifacts (no LLM)"
	@echo "  make local-dashboard-api  Run Streamlit backed by FastAPI + LLM analyst"
	@echo "  make local-api            Run FastAPI locally against DATABASE_URL"
	@echo "  make local-api-loaded     Check/load local Postgres, then run FastAPI"
	@echo "  make local-bootstrap      Load artifacts into local Postgres only if empty"
	@echo "  make local-load           Force reload artifacts into local Postgres"
	@echo "  make local-mlflow         Run MLflow locally on port $(MLFLOW_PORT)"
	@echo "  make local-test           Run tests"
	@echo ""
	@echo "Docker, shippable product:"
	@echo "  make docker-up        Build, initialize, and start the full stack"
	@echo "  make docker-load      Load artifacts only when Docker Postgres is empty"
	@echo "  make docker-reload    Force-reload artifacts into Docker Postgres"
	@echo "  make docker-llm       Pull or refresh the configured Ollama model"
	@echo "  make docker-down      Stop the stack"

local-dashboard:
	API_BASE_URL= $(PYTHON) scripts/run_dashboard.py --csv-only --port $(STREAMLIT_PORT)

local-dashboard-api:
	API_BASE_URL=http://localhost:$(API_PORT) LLM_TIMEOUT_SECONDS=300 $(PYTHON) scripts/run_dashboard.py --api-base-url http://localhost:$(API_PORT) --port $(STREAMLIT_PORT)

local-api:
	DATABASE_URL=$(DATABASE_URL) MLFLOW_TRACKING_URI=$(MLFLOW_TRACKING_URI) $(PYTHON) scripts/run_api.py --port $(API_PORT)

local-api-loaded:
	DATABASE_URL=$(DATABASE_URL) MLFLOW_TRACKING_URI=$(MLFLOW_TRACKING_URI) $(PYTHON) scripts/run_api.py --ensure-db-loaded --port $(API_PORT)

local-bootstrap:
	DATABASE_URL=$(DATABASE_URL) MLFLOW_TRACKING_URI=$(MLFLOW_TRACKING_URI) $(PYTHON) scripts/bootstrap_local_db.py

local-load:
	DATABASE_URL=$(DATABASE_URL) MLFLOW_TRACKING_URI=$(MLFLOW_TRACKING_URI) $(PYTHON) scripts/bootstrap_local_db.py --force

local-mlflow:
	mlflow server --host 127.0.0.1 --port $(MLFLOW_PORT) --backend-store-uri sqlite:///mlruns/mlflow.db --default-artifact-root ./mlruns/artifacts

local-test:
	$(PYTHON) -m pytest -q

docker-up:
	OLLAMA_MODEL=$(OLLAMA_MODEL) docker compose up --build -d

docker-build:
	docker compose build

docker-load:
	docker compose run --rm artifact_loader

docker-reload:
	docker compose run --rm artifact_loader python scripts/bootstrap_local_db.py --force --with-mlflow

docker-llm:
	docker compose exec ollama ollama pull $(OLLAMA_MODEL)

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f api dashboard
