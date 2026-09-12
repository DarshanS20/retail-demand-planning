# Demand Risk Analyst

An end-to-end probabilistic retail demand planning application built on the Walmart M5 dataset. The project turns calibrated four-week demand forecasts into a planner-facing review queue, exposes the results through a FastAPI serving layer, and adds a locally hosted LLM analyst with constrained retrieval tools.

The portfolio focus is not only model training. This repository demonstrates the full path from feature engineering and time-aware evaluation to uncertainty calibration, value-aware prioritization, artifact serving, observability, and containerized delivery.

The central claim is deliberately practical: this is a reliable demand-risk review system, not a perfect demand oracle or automatic inventory optimizer.

## What This Project Does

- Forecasts cumulative item-store unit demand for the next four weeks (T+1 through T+4).
- Trains six store-level LightGBM quantile models per store for central forecasts and 90%/95% uncertainty intervals.
- Applies store-category conformal calibration, with store-level fallback, on a temporally held-out calibration block.
- Converts calibrated upside uncertainty into value exposure using the selling price available at the forecast origin.
- Serves portfolio, store, category, and item-store views through a Streamlit dashboard and FastAPI API.
- Runs a local qwen2.5:7b model through Ollama for page-aware planning explanations.
- Logs model artifacts and lineage to MLflow and audit events to PostgreSQL.

The system is designed for risk-aware human review. It helps planners identify where uncertainty and monetary exposure are highest, while explicitly surfacing segments where model forecasts should be treated cautiously.

## Model Design

| Area | Implementation |
| --- | --- |
| Forecast target | Cumulative demand over the next four weekly periods |
| Forecast grain | Item-store origin rows |
| Core models | 10 stores x 1 horizon x 6 quantiles = 60 LightGBM quantile models |
| Quantiles | q025, q05, q50, q90, q95, q975 |
| Train split | Forecast origins 1-191; labels end by Week 195 |
| Calibration split | Forecast origins 196-243; labels end by Week 247 |
| Holdout test split | Forecast origins 248-269; labels end by Week 273 |
| Deployment origin | Week 273, predicting Weeks 274-277 |
| Training device | CPU |

The compact history feature set is `lag_1w`, `lag_4w`, `lag_52w`, `rolling_sum_4w`, `rolling_std_4w`, and `nonzero_weeks_4w`. The model also uses item/category/department identifiers, forecast-origin selling price, and known event, SNAP, and calendar conditions over T+1 through T+4. Missing early lag values are retained and handled natively by LightGBM, so the first year is not discarded merely to warm up `lag_52w`.

## Performance Highlights

The checked-in holdout evaluation contains 670,780 item-store-origin rows. The clean LightGBM model improves every shared quantile over the previous implementation on exactly the same held-out rows:

| Quantile | Previous model | Clean model | Improvement |
| --- | ---: | ---: | ---: |
| q05 | 1.4828 | 1.4023 | 5.43% |
| q50 | 6.0951 | 5.5131 | 9.55% |
| q90 | 3.5257 | 3.1351 | 11.08% |
| q95 | 2.3527 | 2.0401 | 13.29% |

### Before And After Calibration

Conformalized quantile regression (CQR) estimates corrections from calibration origins 196-243 only. Corrections are fitted by store-category, with store fallback when a group lacks enough rows, and are then audited once on the untouched test block:

| Interval | Raw coverage | Calibrated coverage | Raw coverage gap | Calibrated coverage gap | Raw width | Calibrated width |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nominal 90% interval | 84.42% | 89.80% | 5.58 pp | 0.20 pp | 43.76 | 45.62 |
| Nominal 95% interval | 91.77% | 94.85% | 3.23 pp | 0.15 pp | 56.32 | 58.43 |

The 90% interval width increases by 4.26%; the 95% interval width increases by 3.75%. The corresponding interval scores improve from 68.85 to 68.26 and from 84.40 to 83.46, respectively, so the coverage gains are not explained by width alone. These are holdout diagnostics under a time-ordered split, not SKU-level guarantees.

The source artifacts are committed in:

- `artifacts/m5_demand_planning_clean/metadata.json`
- `artifacts/m5_demand_planning_clean/raw_interval_summary.csv`
- `artifacts/m5_demand_planning_clean/cqr_interval_summary.csv`
- `artifacts/m5_demand_planning_clean/cqr_interval_summary_by_category.csv`

### Failure Analysis

Failure analysis is intentionally kept separate from the two tracked implementation notebooks. The current holdout audit shows that the remaining errors are concentrated in zero-demand transitions, unusually large demand bursts, and stockout/restart-like sequences. A dedicated clean-model failure-analysis notebook can be committed independently without adding diagnostic logic to model training or calibration.

## What This Project Does Not Claim

This project does not claim guaranteed SKU-level coverage, stockout probability estimation, profit/loss optimization, or automatic replenishment decisions. The conformal calibration is evaluated empirically on a temporally held-out block and should be interpreted as marginal coverage over item-store-origin rows, not as a guarantee for every item, segment, or future demand regime.

## Run The Full Application With Docker

### Prerequisites

- Docker Desktop or another Docker Engine with Docker Compose
- At least 8 GB of free memory recommended for the complete local stack
- At least 20 GB of free disk space recommended for images, the Ollama runtime, and the local model volume
- The generated artifacts/ directory included in this repository workspace

### One-Command Startup

Large generated artifacts are tracked with Git LFS. Before the first Compose run from a fresh clone, fetch them on the host:

bash git lfs install git lfs pull

Then start the stack from the repo root:

bash docker compose up --build -d

This builds and starts the complete stack:

| Service | Purpose | URL |
| --- | --- | --- |
| dashboard | Streamlit planner interface | http://localhost:8501 |
| api | FastAPI serving layer and Swagger docs | http://localhost:8000/docs |
| postgres | Forecast, calibration, risk, registry, and LLM audit tables | localhost:5432 |
| mlflow | Experiment tracking and imported model lineage | http://localhost:5050 |
| ollama | Local LLM runtime | http://localhost:11434 |
| artifact_loader | One-time database bootstrap job | Runs automatically |

On the first launch, Ollama downloads qwen2.5:7b into a persistent Docker volume and the artifact loader hydrates PostgreSQL. Later launches reuse the model volume and skip the database import when serving rows are already present.

Track startup progress:

bash docker compose ps docker compose logs -f api dashboard

Stop the application:

bash docker compose down

### Docker Packaging Notes

Docker Compose is the only supported product entry point because the application contains several cooperating services. The Compose file lives at the repo root in docker-compose.yml, so docker compose up works with no extra flags. Do not run the root Dockerfile directly with docker build / docker run; Compose uses that file only as a set of named build targets for api, dashboard, mlflow, and ollama.

Generated model artifacts remain mounted read-only from ./artifacts. This avoids copying several gigabytes of immutable outputs into each application image and keeps rebuilds fast.

Useful maintenance commands:

bash # Force-reload Postgres after regenerating artifacts docker compose run --rm artifact_loader python scripts/bootstrap_local_db.py --force --with-mlflow  # Override the LLM model (defaults to qwen2.5:7b) OLLAMA_MODEL=qwen2.5:7b docker compose up --build -d

## Dashboard Experience

The dashboard contains three planner workflows:

- Planning Snapshot: portfolio exposure summary and prioritized review queue.
- Store View: store and category drilldown with calibrated coverage diagnostics.
- SKU / Item-Store View: demand history, scenario forecasts, calibrated uncertainty, and row-level explanation.

The LLM analyst is scoped to the active page and filters. It can explain supported demand-risk metrics through predefined tools, while guardrails block unsupported replenishment, stockout, profit/loss, and week-by-week claims inside the cumulative four-week target.

## API Highlights

Once the stack is running, the most useful endpoints are:

text GET  /health GET  /forecast/snapshot GET  /risk/review-queue GET  /calibration/summary GET  /models/registry POST /analyst/query POST /analyst/explain-row GET  /analyst/audit

Full interactive documentation is available at http://localhost:8000/docs.

## Local Development

The lightest development path runs the dashboard directly from generated CSV artifacts:

bash make local-dashboard

For local API and LLM development without Docker:

bash conda activate demand-risk python3 --version  # should be Python 3.11.x python3 -m pip install -r requirements-artifacts.txt -r requirements-dashboard.txt ollama serve make local-app

The detailed local setup steps are documented in LOCAL_RUNBOOK.md.

## Repository Guide

text dashboard/                 Streamlit views and analyst interface src/api/                   FastAPI routes and schemas src/artifacts/             Artifact validation and dashboard adapters src/data/                  Weekly data and feature construction src/llm/                   Analyst prompts, tools, guards, and audit helpers src/risk/                  Calibrated value-exposure logic and review queue src/serving/               PostgreSQL repositories and artifact loading src/tracking/              MLflow integration exploration/               Modeling and calibration notebooks artifacts/                 Serialized models, predictions, and evaluation outputs docker/                    Service-specific Dockerfiles tests/                     Serving, calibration, guardrail, and analyst tests

## Verification

Run the Python test suite:

bash make local-test

Validate the Compose configuration:

bash docker compose config

GitHub Actions runs a Docker Compose smoke test with docker-compose.ci.yml. That CI stack hydrates Git LFS artifacts, loads Postgres, starts MLflow, API, and dashboard, and skips the expensive Ollama model pull.
### Prompt guard model

Prompt classification uses a separate Ollama model (`OLLAMA_GUARD_MODEL`, default
`qwen2.5:1.5b`); the analyst continues to use `OLLAMA_MODEL` (`qwen2.5:7b`).
A compact policy replaces the keyword intent classifier. The guard receives the
question, normalized conversation history, and active scope, and returns one
validated JSON intent with no tool access. Scope enforcement and deterministic
answer checks remain in place.

Docker Compose pulls both models before marking Ollama ready. For a host-run
Ollama service, pull the guard model before starting the API:

```bash
ollama pull qwen2.5:1.5b
```

Override `OLLAMA_GUARD_MODEL` in `.env` for Compose or export it for a host-run API.
Guard calls have a 30-second read timeout and a 64-token output limit. Missing
models, failed requests, invalid decisions, and inputs exceeding the 6,000-byte
serialized context budget block the request before analyst/tool execution;
shorten the conversation if it exceeds that budget. There is no permissive fallback.

This reduces classification code and uses a smaller model than the analyst, but
adds an inference call compared with regex checks. Latency and memory usage depend
on hardware and whether both models can remain loaded. The model's semantic
accuracy must be evaluated; a valid JSON response alone does not establish it.
Run the optional live regression cases against your selected guard model:

```bash
RUN_GUARD_EVAL=1 python3 -m pytest -q tests/test_prompt_guard.py -k live
```

### Backend dependency and response contracts

Use Python 3.11 or newer. `requirements-api.txt` installs the serving API and LLM
runtime. `requirements-artifacts.txt` includes that runtime plus artifact generation,
model inference, and MLflow import dependencies. Local commands that bootstrap the
database (`make local-api`, `make local-app`, `make local-load`) should use the
artifact requirements. Docker builds `api` and `artifacts` separately; the
`artifact_loader` service uses the latter.

LLM tools reuse successful results within a single analyst request, including
forecast context and playbook inputs shared by planning advice. Returned values
are copied so callers cannot mutate the cache; failed calls can be retried. The
planning packet returns derived advice, while the full scenarios remain available
through `get_revenue_exposure_playbook`.

Analyst responses must provide a validated `structured_response` or a normalized
`AnalystAnswer` tool call. Free text, embedded/fenced JSON, and raw provider tool
metadata are no longer treated as completed answers; missing structured output
returns the existing analyst-unavailable error.
