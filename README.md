# Demand Risk Analyst

An end-to-end probabilistic demand-planning system built on the Walmart M5 dataset. It combines leakage-safe feature engineering, store-level LightGBM quantile forecasting, conformal uncertainty calibration, value-based risk prioritization, and a planner-facing application served through FastAPI and Streamlit.

## What This Project Does

- Forecasts cumulative item-store unit demand for the next four weeks (T+1 through T+4).
- Trains six store-level LightGBM quantile models per store for central forecasts and 90%/95% uncertainty intervals.
- Applies store-category conformal calibration, with store-level fallback, on a temporally held-out calibration block.
- Converts calibrated upside uncertainty into value exposure using the selling price available at the forecast origin.
- Serves portfolio, store, category, and item-store views through a Streamlit dashboard and FastAPI API.
- Runs a local qwen2.5:7b model through Ollama for page-aware planning explanations.
- Logs model artifacts and lineage to MLflow and audit events to PostgreSQL.

The system supports risk-aware human review by identifying the item-store forecasts with the greatest uncertainty and potential monetary exposure.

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

## Held-Out Evaluation

The final evaluation contains 670,780 item-store-origin rows from forecast origins 248-269. Conformalized quantile regression (CQR) estimates corrections from calibration origins 196-243 only. Corrections are fitted by store-category, with store fallback when a group lacks sufficient data, and are evaluated once on the untouched test block.

| Interval | Raw coverage | Calibrated coverage | Raw coverage gap | Calibrated coverage gap | Raw width | Calibrated width |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nominal 90% interval | 84.42% | 89.80% | 5.58 pp | 0.20 pp | 43.76 | 45.62 |
| Nominal 95% interval | 91.77% | 94.85% | 3.23 pp | 0.15 pp | 56.32 | 58.43 |

Calibration brings both intervals close to their nominal coverage. The 90% interval width increases by 4.26% while its interval score improves from 68.85 to 68.26. The 95% interval width increases by 3.75% while its interval score improves from 84.40 to 83.46. Lower interval scores indicate a better balance between coverage and interval width.

The source artifacts are committed in:

- `artifacts/m5_demand_planning_clean/metadata.json`
- `artifacts/m5_demand_planning_clean/raw_interval_summary.csv`
- `artifacts/m5_demand_planning_clean/cqr_interval_summary.csv`
- `artifacts/m5_demand_planning_clean/cqr_interval_summary_by_category.csv`

## Scope and Limitations

The forecasts estimate cumulative unit demand rather than inventory requirements or replenishment quantities. Conformal coverage is measured marginally across held-out item-store-origin rows and does not guarantee coverage for every SKU or future demand regime. Stockout probability and latent lost demand are outside the model scope because M5 does not provide inventory-availability observations.

## Run The Full Application With Docker

### Prerequisites

- Docker Desktop or another Docker Engine with Docker Compose
- At least 8 GB of free memory recommended for the complete local stack
- At least 20 GB of free disk space recommended for images, the Ollama runtime, and the local model volume
- The generated artifacts/ directory included in this repository workspace

### One-Command Startup

Large generated artifacts are tracked with Git LFS. Before the first Compose run from a fresh clone, fetch them on the host:

```bash
git lfs install
git lfs pull
```

Then start the stack from the repo root:

```bash
docker compose up --build -d
```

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

## Dashboard Experience

The dashboard contains three planner workflows:

- Planning Snapshot: portfolio exposure summary and prioritized review queue.
- Store View: store and category drilldown with calibrated coverage diagnostics.
- SKU / Item-Store View: demand history, scenario forecasts, calibrated uncertainty, and row-level explanation.

The LLM analyst is scoped to the active page and filters. It can explain supported demand-risk metrics through predefined tools, while guardrails block unsupported replenishment, stockout, profit/loss, and week-by-week claims inside the cumulative four-week target.
