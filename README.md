# Demand Risk Analyst

An end-to-end probabilistic retail demand planning application built on the Walmart M5 dataset. The project turns calibrated four-week demand forecasts into a planner-facing review queue, exposes the results through a FastAPI serving layer, and adds a locally hosted LLM analyst with constrained retrieval tools.

The portfolio focus is not only model training. This repository demonstrates the full path from feature engineering and time-aware evaluation to uncertainty calibration, value-aware prioritization, artifact serving, observability, and containerized delivery.

The central claim is deliberately practical: this is a reliable demand-risk review system, not a perfect demand oracle or automatic inventory optimizer.

## What This Project Does

- Forecasts cumulative item-store unit demand for the next four weeks (T+1 through T+4).
- Trains store-level LightGBM quantile models for typical, high-demand, and stress demand scenarios.
- Applies store-level conformal calibration to improve empirical marginal interval coverage on a temporally held-out test block.
- Audits coverage across demand segments, intermittency regimes, stores, categories, and item-store series to identify where uncertainty remains less reliable.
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
| Core models | 10 stores x 1 horizon x 4 quantiles = 40 LightGBM quantile models |
| Core quantiles | q05, q50, q90, q95 |
| 95% boundary models | 10 stores x 1 horizon x 2 quantiles = 20 additional q025 and q975 models |
| Train split | Forecast-origin Weeks 1-195 |
| Calibration split | Forecast-origin Weeks 196-247 |
| Holdout test split | Forecast-origin Weeks 248-269 |
| Deployment origin | Week 273, predicting Weeks 274-277 |
| Benchmark | Same-week-last-year seasonal naive forecast scaled to four weeks |

The main feature set includes lagged demand, rolling demand behavior, intermittent-demand indicators, selling price, price change, calendar seasonality, and event flags. Split boundaries are based on forecast origin to prevent calibration and test origins from being used for model fitting.

## Performance Highlights

The checked-in holdout evaluation contains 670,780 item-store-origin rows. Compared with the seasonal naive benchmark, the LightGBM quantile models materially reduce pinball loss:

| Quantile | Seasonal naive pinball loss | LightGBM pinball loss | Improvement |
| --- | ---: | ---: | ---: |
| q50 | 11.1300 | 6.0952 | 45.24% |
| q90 | 6.4579 | 3.5299 | 45.34% |
| q95 | 4.7884 | 2.4097 | 49.68% |

### Before And After Calibration

Conformalized quantile regression (CQR) improves empirical marginal coverage by widening intervals selectively at store level. The resulting intervals land close to their intended coverage on the temporally held-out test block:

| Interval | Raw coverage | Calibrated coverage | Raw coverage gap | Calibrated coverage gap | Raw width | Calibrated width |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nominal 90% interval | 81.89% | 89.42% | 8.11 pp | 0.58 pp | 44.94 | 47.83 |
| Nominal 95% interval | 88.13% | 94.53% | 6.87 pp | 0.47 pp | 57.52 | 61.64 |

The 90% interval width increases by 6.45%; the 95% interval width increases by 7.18%. These figures are holdout diagnostics under a time-ordered split, not universal finite-sample guarantees. Since retail demand is non-stationary and item-level behavior is heterogeneous, the project also reports conditional diagnostics by segment.

The source artifacts are committed in:

- artifacts/m5_demand_planning/benchmark_comparison.csv
- artifacts/m5_demand_planning/cqr_interval_summary.csv
- artifacts/q95/m5_demand_planning_cqr95/cqr95_interval_summary.csv

### Failure Analysis

Aggregate coverage can hide segment-level differences. A dedicated failure-analysis notebook evaluates coverage by business segment, demand regime, intermittency, store, category, and individual item-store series.

| Segment | Calibrated 90% upper miss rate | Calibrated 95% upper miss rate |
| --- | ---: | ---: |
| Fast movers | 6.8% | 3.8% |
| Slow movers | 8.3% | 5.1% |
| High-value sparse items | 15.8% | 10.9% |

The analysis shows that calibrated intervals work well for common demand regimes such as fast movers and most slow movers, while high-value sparse items remain harder to cover due to bursty demand and limited segment-level calibration evidence.

This indicates that store-level CQR is useful as a stable marginal calibration layer, but it does not fully solve conditional undercoverage for bursty sparse items. Those items are therefore treated as higher-risk review candidates rather than automatically trusted forecasts.

The failure-analysis notebook is exploration/06_failure_analysis_by_segment.ipynb.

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

bash conda activate demand-risk python3 --version  # should be Python 3.11.x python3 -m pip install -r requirements-api.txt -r requirements-dashboard.txt ollama serve make local-app 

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
