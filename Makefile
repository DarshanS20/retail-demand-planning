PYTHON ?= python3
STREAMLIT_PORT ?= 8501
API_PORT ?= 8000
MLFLOW_PORT ?= 5050
OLLAMA_MODEL ?= qwen2.5:7b
OLLAMA_URL ?= http://localhost:11434
OLLAMA_FLASH_ATTENTION ?= 1
OLLAMA_KV_CACHE_TYPE ?= q8_0
DATABASE_URL ?= postgresql://demand_user:demand_pass@localhost:5432/demand_risk
MLFLOW_TRACKING_URI ?= http://localhost:$(MLFLOW_PORT)
COMPOSE ?= docker compose

.PHONY: help local-ollama local-dashboard local-app local-api local-load local-test docker-up docker-build docker-reload docker-down docker-logs

help:
	@echo "Local development helpers (no Docker):"
	@echo "  make local-ollama     Start Ollama with flash attention + q8_0 KV cache tuning"
	@echo "  make local-dashboard  Run Streamlit directly from CSV artifacts (no API/LLM)"
	@echo "  make local-app        Load local Postgres if needed, run FastAPI, then run Streamlit"
	@echo "  make local-api        Load local Postgres if needed, then run FastAPI only"
	@echo "  make local-load       Force reload local Postgres from artifacts"
	@echo "  make local-test       Run tests"
	@echo ""
	@echo "Docker convenience wrappers (equivalent to running 'docker compose ...' from repo root):"
	@echo "  make docker-up      Build, initialize, and start the full stack"
	@echo "  make docker-reload  Force-reload artifacts into Docker Postgres"
	@echo "  make docker-down    Stop the stack"
	@echo "  make docker-logs    Follow API and dashboard logs"

local-ollama:
	OLLAMA_FLASH_ATTENTION=$(OLLAMA_FLASH_ATTENTION) OLLAMA_KV_CACHE_TYPE=$(OLLAMA_KV_CACHE_TYPE) ollama serve

local-dashboard:
	API_BASE_URL= $(PYTHON) scripts/run_dashboard.py --csv-only --port $(STREAMLIT_PORT)

local-api:
	DATABASE_URL=$(DATABASE_URL) MLFLOW_TRACKING_URI=$(MLFLOW_TRACKING_URI) OLLAMA_ENABLED=true OLLAMA_URL=$(OLLAMA_URL) OLLAMA_MODEL=$(OLLAMA_MODEL) $(PYTHON) scripts/run_api.py --ensure-db-loaded --port $(API_PORT)

local-app:
	@echo "Starting local API on http://localhost:$(API_PORT). Start Ollama separately with 'make local-ollama' before using analyst chat."
	@DATABASE_URL=$(DATABASE_URL) MLFLOW_TRACKING_URI=$(MLFLOW_TRACKING_URI) OLLAMA_ENABLED=true OLLAMA_URL=$(OLLAMA_URL) OLLAMA_MODEL=$(OLLAMA_MODEL) $(PYTHON) scripts/run_api.py --ensure-db-loaded --port $(API_PORT) & \
	api_pid=$$!; \
	trap 'kill $$api_pid 2>/dev/null || true' EXIT INT TERM; \
	waited=0; \
	until curl --silent --fail http://localhost:$(API_PORT)/health >/dev/null; do \
		if ! kill -0 $$api_pid 2>/dev/null; then echo "Local API exited before becoming healthy."; exit 1; fi; \
		if [ $$waited -ge 60 ]; then echo "Timed out waiting for local API health."; exit 1; fi; \
		waited=$$((waited + 1)); \
		sleep 1; \
	done; \
	API_BASE_URL=http://localhost:$(API_PORT) LLM_TIMEOUT_SECONDS=300 $(PYTHON) scripts/run_dashboard.py --api-base-url http://localhost:$(API_PORT) --port $(STREAMLIT_PORT)

local-load:
	DATABASE_URL=$(DATABASE_URL) MLFLOW_TRACKING_URI=$(MLFLOW_TRACKING_URI) $(PYTHON) scripts/bootstrap_local_db.py --force

local-test:
	$(PYTHON) -m pytest -q

docker-up:
	OLLAMA_MODEL=$(OLLAMA_MODEL) $(COMPOSE) up --build -d

docker-build:
	$(COMPOSE) build

docker-reload:
	$(COMPOSE) run --rm artifact_loader python scripts/bootstrap_local_db.py --force --with-mlflow

docker-down:
	$(COMPOSE) down

docker-logs:
	$(COMPOSE) logs -f api dashboard
