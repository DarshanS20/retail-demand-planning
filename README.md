# Demand Risk Analyst

Demand Risk Analyst is a planning-review application built around the existing Walmart M5 h=4 probabilistic forecasting workflow. The modeling notebooks produce store-level LightGBM quantile artifacts, 90% and 95% store-level CQR calibration artifacts, seasonal naive comparisons, dashboard-ready CSVs, and calibrated value exposure fields.

The repo supports two execution modes:

- Local mode for day-to-day development without Docker.
- Docker mode as the shippable product path with Postgres, FastAPI, Streamlit, MLflow, Ollama, and artifact loading.

This is not an inventory optimization system. The project explains cumulative 4-week demand uncertainty and calibrated value exposure; it does not recommend replenishment quantities, stockout probabilities, profit/loss, or week-by-week decomposition inside the h=4 target.

## Current Forecasting Design

- Target: cumulative 4-week demand from `T+1` through `T+4`.
- Split: train Weeks 1-195, calibration Weeks 196-247, diagnostic forecast artifact Weeks 248-269, deployment origin Week 273.
- Main models: `10 stores × h=4 × q05/q50/q90/q95 = 40` LightGBM quantile models.
- 90% CQR: store-level non-shrinking correction over `[raw_q05, raw_q95]`.
- 95% CQR: separate q025/q975 boundary models plus store-level non-shrinking correction.
- Planner-facing exposure: calibrated CQR upper-bound exposure, not raw q95 scenario value.

## Local Run, No Docker

Local API/LLM development now requires Python 3.10+ because the analyst uses LangChain 1.x agents. The Docker path uses Python 3.11.

Lightest path, dashboard from CSV artifacts:

```bash
conda activate demand-risk
make local-dashboard
```

Open:

```text
Dashboard: http://localhost:8501
```

Full local path with local Postgres/FastAPI/MLflow is documented in [LOCAL_RUNBOOK.md](/Users/darshan/Documents/Projects/retail-demand-planning/LOCAL_RUNBOOK.md).

For API-backed local mode, load the local serving DB from generated artifacts first:

```bash
make local-bootstrap
make local-api-loaded
```

## Run With Docker

Docker is the shippable product path. Build and start the stack:

```bash
make docker-up
```

Load existing artifacts into Postgres:

```bash
make docker-load
```

Open:

```text
Dashboard: http://localhost:8501
API:       http://localhost:8000/health
MLflow:    http://localhost:5050
Ollama:    http://localhost:11434
```

Pull the default local LLM when needed:

```bash
make docker-llm
```

## Local Dashboard Artifacts

To regenerate dashboard CSVs from the current notebook artifacts:

```bash
python scripts/generate_dashboard_artifacts.py
```

To force CSV mode even when `API_BASE_URL` is set:

```bash
python scripts/run_dashboard.py --csv-only
```

## Services

- `postgres`: serving database for forecast, CQR, risk, model registry, and LLM audit tables.
- `mlflow`: model lifecycle tracking for future model updates and artifact lineage.
- `api`: FastAPI backend for runs, forecasts, risk queues, calibration summaries, model registry, and analyst endpoints.
- `dashboard`: Streamlit planner UI, with API-first loading and CSV fallback.
- `ollama`: local lightweight LLM runtime.
- `artifact_loader`: one-off loader that validates current artifacts and loads Postgres.

## Dashboard Pages

- Planning Snapshot: portfolio-level calibrated demand exposure and review queue.
- Store View: store/category drilldown, calibrated exposure ranking, and coverage diagnostics.
- SKU / Item-Store View: item-store history, central forecast, calibrated uncertainty, and planner context.

Raw quantiles remain available for SQL lineage and diagnostics. The primary planner-facing uncertainty fields are `lower_90_cqr`, `upper_90_cqr`, `lower_95_cqr`, and `upper_95_cqr`.

## LLM Analyst

The analyst is scoped to the active dashboard context. It uses predefined retrieval tools rather than arbitrary SQL, and guardrails block unsupported inventory, replenishment, stockout, profit/loss, and week-by-week h=4 claims. All analyst requests are designed to be audit logged in Postgres.
