from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.artifacts.dashboard_adapter import RUN_ID
from src.risk.reason_codes import parse_reason_codes
from src.storage.db import PROJECT_ROOT, connect, run_sql_file
from src.tracking.mlflow_utils import EXPERIMENTS, configure_mlflow


ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "m5_demand_planning"
DASHBOARD_DIR = ARTIFACT_DIR / "dashboard"
Q95_ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "q95" / "m5_demand_planning_cqr95"
SCHEMA_PATH = PROJECT_ROOT / "src" / "storage" / "create_tables.sql"
MODEL_RE = re.compile(r"^lgb_(?P<store_id>.+)_h(?P<horizon>\d+)_(?P<quantile>q\d+)\.txt$")
Q95_MODEL_RE = re.compile(r"^lgb_cqr95_(?P<store_id>.+)_h(?P<horizon>\d+)_(?P<quantile>q\d+)\.txt$")


def _none_if_na(value):
    if isinstance(value, (list, tuple, dict)):
        return value
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def insert_dataframe(table: str, frame: pd.DataFrame, columns: list[str]) -> None:
    if frame.empty:
        print(f"  [{table}] skipped — empty dataframe")
        return
    n = len(frame)
    print(f"  [{table}] inserting {n:,} rows ...", flush=True)
    t0 = time.time()
    rows = [tuple(_none_if_na(value) for value in row) for row in frame[columns].itertuples(index=False, name=None)]
    placeholders = ", ".join(["%s"] * len(columns))
    column_sql = ", ".join(columns)
    query = f"INSERT INTO {table} ({column_sql}) VALUES ({placeholders}) ON CONFLICT DO NOTHING"
    with connect() as conn:
        with conn.cursor() as cur:
            cur.executemany(query, rows)
        conn.commit()
    print(f"  [{table}] done — {n:,} rows in {time.time() - t0:.1f}s", flush=True)


def load_csv(name: str, directory: Path = DASHBOARD_DIR) -> pd.DataFrame:
    path = directory / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing dashboard artifact: {path}")
    if _is_git_lfs_pointer(path):
        relative_path = path.relative_to(PROJECT_ROOT)
        raise RuntimeError(
            f"Dashboard artifact {relative_path} is a Git LFS pointer, not the real CSV. "
            "Fetch the large artifacts on the host before starting Docker Compose:\n\n"
            "  git lfs install\n"
            "  git lfs pull\n"
        )
    return pd.read_csv(path)


def _is_git_lfs_pointer(path: Path) -> bool:
    with path.open("rb") as f:
        first_line = f.readline(128)
    return first_line == b"version https://git-lfs.github.com/spec/v1\n"


def load_metadata() -> dict[str, object]:
    metadata = {}
    for path in [
        ARTIFACT_DIR / "metadata.json",
        ARTIFACT_DIR / "cqr_metadata.json",
        Q95_ARTIFACT_DIR / "cqr95_metadata.json",
        DASHBOARD_DIR / "dashboard_metadata.json",
    ]:
        if path.exists():
            with path.open() as f:
                metadata[path.name] = json.load(f)
    return metadata


def build_forecast_runs(forecast_runs: pd.DataFrame, metadata: dict[str, object]) -> pd.DataFrame:
    frame = forecast_runs.copy()
    if "horizon" not in frame:
        frame["horizon"] = 4
    if "planning_window_label" not in frame:
        frame["planning_window_label"] = "Weeks 274-277"
    frame["model_family"] = "lightgbm_quantile"
    frame["calibration_version"] = metadata.get("cqr_metadata.json", {}).get("version", "cqr90+cqr95")
    frame["mlflow_parent_run_id"] = pd.NA
    frame["status"] = "loaded"
    return frame[
        [
            "run_id",
            "forecast_origin_week",
            "horizon",
            "planning_window_label",
            "model_family",
            "model_version",
            "calibration_version",
            "mlflow_parent_run_id",
            "created_at",
            "status",
            "notes",
        ]
    ]


def build_forecast_item_store(forecasts: pd.DataFrame, actuals: pd.DataFrame) -> pd.DataFrame:
    actual_cols = ["forecast_origin_week", "store_id", "item_id", "horizon_weeks", "actual_cumulative_demand"]
    frame = forecasts.merge(actuals[actual_cols], on=actual_cols[:-1], how="left")
    frame["horizon"] = frame["horizon_weeks"]
    frame["sell_price_at_origin"] = frame.get("sell_price")
    for source, target in {
        "raw_q025": "raw_q025_h4",
        "raw_q05": "raw_q05_h4",
        "raw_q50": "raw_q50_h4",
        "raw_q90": "raw_q90_h4",
        "raw_q95": "raw_q95_h4",
        "raw_q975": "raw_q975_h4",
        "lower_90_cqr": "lower_90_cqr_h4",
        "upper_90_cqr": "upper_90_cqr_h4",
        "lower_95_cqr": "lower_95_cqr_h4",
        "upper_95_cqr": "upper_95_cqr_h4",
        "q50_value": "q50_value_h4",
        "upper_90_cqr_value": "upper_90_cqr_value_h4",
        "upper_95_cqr_value": "upper_95_cqr_value_h4",
        "calibrated_90_upside_unit_exposure": "calibrated_90_upside_unit_exposure_h4",
        "calibrated_95_upside_unit_exposure": "calibrated_95_upside_unit_exposure_h4",
        "calibrated_90_upside_value_exposure": "calibrated_90_upside_value_exposure_h4",
        "calibrated_95_upside_value_exposure": "calibrated_95_upside_value_exposure_h4",
    }.items():
        frame[target] = frame[source] if source in frame else pd.NA
    frame["target_known"] = frame["actual_cumulative_demand"].notna()
    return frame


def build_model_registry(mlflow_run_lookup: dict[str, str] | None = None) -> pd.DataFrame:
    rows = []
    lookup = mlflow_run_lookup or {}
    for directory, pattern, family in [
        (ARTIFACT_DIR, MODEL_RE, "lightgbm_quantile"),
        (Q95_ARTIFACT_DIR, Q95_MODEL_RE, "lightgbm_quantile_cqr95_boundary"),
    ]:
        for path in sorted(directory.glob("*.txt")):
            match = pattern.match(path.name)
            if not match:
                continue
            store_id = match.group("store_id")
            horizon = int(match.group("horizon"))
            quantile_label = match.group("quantile")
            quantile = float("0." + quantile_label[1:]) if quantile_label not in {"q50"} else 0.50
            model_id = f"{family}_{store_id}_h{horizon}_{quantile_label}"
            run_id = lookup.get(model_id)
            rows.append(
                {
                    "model_id": model_id,
                    "model_family": family,
                    "store_id": store_id,
                    "horizon": horizon,
                    "quantile": quantile,
                    "quantile_label": quantile_label,
                    "artifact_path": str(path.relative_to(PROJECT_ROOT)),
                    "mlflow_run_id": run_id,
                    "mlflow_model_uri": f"runs:/{run_id}/model" if run_id else None,
                    "model_stage": "artifact",
                    "training_start_week": 1,
                    "training_end_week": 195,
                }
            )
    return pd.DataFrame(rows)


def build_cqr_corrections() -> pd.DataFrame:
    rows = []
    if (ARTIFACT_DIR / "cqr_corrections_by_store.csv").exists():
        cqr90 = pd.read_csv(ARTIFACT_DIR / "cqr_corrections_by_store.csv")
        for row in cqr90.itertuples(index=False):
            rows.append(
                {
                    "run_id": RUN_ID,
                    "store_id": row.store_id,
                    "interval_level": 0.90,
                    "lower_quantile": 0.05,
                    "upper_quantile": 0.95,
                    "qhat": row.cqr_qhat,
                    "n_calibration_rows": int(row.n_calibration_rows),
                    "calibration_start_week": 196,
                    "calibration_end_week": 247,
                    "score_definition": "max(raw_q05 - target, target - raw_q95, 0)",
                    "non_shrinking": True,
                }
            )
    if (Q95_ARTIFACT_DIR / "cqr95_corrections_by_store.csv").exists():
        cqr95 = pd.read_csv(Q95_ARTIFACT_DIR / "cqr95_corrections_by_store.csv")
        for row in cqr95.itertuples(index=False):
            rows.append(
                {
                    "run_id": RUN_ID,
                    "store_id": row.store_id,
                    "interval_level": 0.95,
                    "lower_quantile": 0.025,
                    "upper_quantile": 0.975,
                    "qhat": row.cqr95_qhat,
                    "n_calibration_rows": int(row.n_calibration_rows),
                    "calibration_start_week": 196,
                    "calibration_end_week": 247,
                    "score_definition": "max(raw_q025 - target, target - raw_q975, 0)",
                    "non_shrinking": True,
                }
            )
    return pd.DataFrame(rows)


def build_calibration_summary() -> pd.DataFrame:
    rows = []
    summary90_path = ARTIFACT_DIR / "cqr_store_summary.csv"
    if summary90_path.exists():
        for row in pd.read_csv(summary90_path).itertuples(index=False):
            rows.append(
                {
                    "run_id": RUN_ID,
                    "store_id": row.store_id,
                    "interval_level": 0.90,
                    "raw_coverage": row.raw_coverage_90,
                    "cqr_coverage": row.cqr_coverage_90,
                    "qhat": row.mean_cqr_qhat,
                    "avg_raw_interval_width": row.raw_interval_width,
                    "avg_cqr_interval_width": row.cqr_interval_width,
                    "n_rows": int(row.n_rows),
                }
            )
    summary95_path = Q95_ARTIFACT_DIR / "cqr95_store_summary.csv"
    corrections95 = pd.read_csv(Q95_ARTIFACT_DIR / "cqr95_corrections_by_store.csv") if (Q95_ARTIFACT_DIR / "cqr95_corrections_by_store.csv").exists() else pd.DataFrame()
    qhat95 = dict(zip(corrections95.get("store_id", []), corrections95.get("cqr95_qhat", [])))
    if summary95_path.exists():
        for row in pd.read_csv(summary95_path).itertuples(index=False):
            rows.append(
                {
                    "run_id": RUN_ID,
                    "store_id": row.store_id,
                    "interval_level": 0.95,
                    "raw_coverage": row.coverage_95_raw,
                    "cqr_coverage": row.coverage_95_cqr95,
                    "qhat": qhat95.get(row.store_id),
                    "avg_raw_interval_width": row.mean_interval_width_raw,
                    "avg_cqr_interval_width": row.mean_interval_width_cqr95,
                    "n_rows": int(row.n_rows_cqr95),
                }
            )
    return pd.DataFrame(rows)


def build_risk_tables(forecasts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    risk = forecasts.copy()
    risk["horizon"] = risk["horizon_weeks"]
    risk["priority_score"] = pd.to_numeric(risk["calibrated_90_upside_value_exposure"], errors="coerce").fillna(0)
    risk["priority_rank_portfolio"] = risk["priority_score"].rank(method="first", ascending=False).astype(int)
    risk["priority_rank_store"] = risk.groupby("store_id")["priority_score"].rank(method="first", ascending=False).astype(int)
    risk["priority_rank_category"] = risk.groupby("cat_id")["priority_score"].rank(method="first", ascending=False).astype(int)
    risk["primary_reason"] = risk["review_reason"].fillna("Calibrated value exposure")
    risk["reason_codes"] = risk["primary_reason"].apply(parse_reason_codes)
    risk["calibration_risk_flag"] = risk["upper_95_cqr"].notna() & risk["upper_90_cqr"].notna()

    category_by_store = (
        risk.groupby(["forecast_origin_week", "horizon", "store_id", "cat_id"], as_index=False)
        .agg(exposure=("calibrated_90_upside_value_exposure", "sum"))
        .sort_values(["forecast_origin_week", "horizon", "store_id", "exposure"], ascending=[True, True, True, False])
    )
    top_category = category_by_store.drop_duplicates(["forecast_origin_week", "horizon", "store_id"])

    store_summary = (
        risk.groupby(["run_id", "forecast_origin_week", "horizon", "store_id"], as_index=False)
        .agg(
            n_item_store_rows=("item_id", "size"),
            sum_q50_value_h4=("q50_value", "sum"),
            sum_upper_90_cqr_value_h4=("upper_90_cqr_value", "sum"),
            sum_upper_95_cqr_value_h4=("upper_95_cqr_value", "sum"),
            sum_calibrated_90_upside_value_exposure_h4=("calibrated_90_upside_value_exposure", "sum"),
            sum_calibrated_95_upside_value_exposure_h4=("calibrated_95_upside_value_exposure", "sum"),
            n_review_flagged_rows=("review_needed", "sum"),
        )
        .merge(top_category[["forecast_origin_week", "horizon", "store_id", "cat_id"]], on=["forecast_origin_week", "horizon", "store_id"], how="left")
        .rename(columns={"cat_id": "top_category_by_exposure"})
    )
    category_summary = (
        risk.groupby(["run_id", "forecast_origin_week", "horizon", "store_id", "cat_id", "dept_id"], as_index=False)
        .agg(
            n_item_store_rows=("item_id", "size"),
            sum_q50_value_h4=("q50_value", "sum"),
            sum_calibrated_90_upside_value_exposure_h4=("calibrated_90_upside_value_exposure", "sum"),
            sum_calibrated_95_upside_value_exposure_h4=("calibrated_95_upside_value_exposure", "sum"),
            n_review_flagged_rows=("review_needed", "sum"),
        )
    )
    return risk, store_summary, category_summary


def log_existing_artifacts_to_mlflow() -> dict[str, str]:
    mlflow = configure_mlflow()
    if mlflow is None:
        return {}
    lookup = {}
    mlflow.set_experiment(EXPERIMENTS["main"])
    with mlflow.start_run(run_name="existing_h4_artifact_import") as parent:
        mlflow.set_tags(
            {
                "workflow": "artifact_import",
                "split_design": "contiguous_forecast_origin",
                "target": "target_h4",
                "planner_value_policy": "calibrated_upper_bound_exposure",
            }
        )
        for artifact in [ARTIFACT_DIR / "metadata.json", ARTIFACT_DIR / "test_metrics.csv", DASHBOARD_DIR / "dashboard_metadata.json"]:
            if artifact.exists():
                mlflow.log_artifact(str(artifact), artifact_path="metadata")
        for model in sorted(ARTIFACT_DIR.glob("lgb_*_h4_q*.txt")):
            match = MODEL_RE.match(model.name)
            if not match:
                continue
            store_id = match.group("store_id")
            quantile_label = match.group("quantile")
            model_id = f"lightgbm_quantile_{store_id}_h4_{quantile_label}"
            with mlflow.start_run(run_name=model_id, nested=True) as child:
                mlflow.log_params(
                    {
                        "store_id": store_id,
                        "horizon": 4,
                        "quantile": quantile_label,
                        "training_start_week": 1,
                        "training_end_week": 195,
                        "objective": "quantile",
                    }
                )
                mlflow.set_tags({"model_family": "lightgbm", "target": "target_h4"})
                mlflow.log_artifact(str(model), artifact_path="model")
                lookup[model_id] = child.info.run_id
        lookup["parent_main"] = parent.info.run_id
    return lookup


def insert_all(reset_schema: bool = True, log_mlflow: bool = True) -> None:
    t_total = time.time()
    if reset_schema:
        print("[1/9] Recreating schema ...", flush=True)
        run_sql_file(SCHEMA_PATH)
        print(f"      schema ready", flush=True)

    print("[2/9] Logging models to MLflow ...", flush=True)
    mlflow_lookup = log_existing_artifacts_to_mlflow() if log_mlflow else {}

    print("[3/9] Loading CSVs from disk ...", flush=True)
    metadata = load_metadata()
    forecast_runs = build_forecast_runs(load_csv("forecast_runs"), metadata)
    forecasts = load_csv("forecasts")
    print(f"      forecasts.csv — {len(forecasts):,} rows", flush=True)
    actuals = load_csv("actuals")
    print(f"      actuals.csv   — {len(actuals):,} rows", flush=True)
    metrics = load_csv("forecast_metrics")
    print(f"      forecast_metrics.csv — {len(metrics):,} rows", flush=True)

    print("[4/9] Building forecast_item_store ...", flush=True)
    forecast_item_store = build_forecast_item_store(forecasts, actuals)
    print(f"      {len(forecast_item_store):,} rows", flush=True)

    print("[5/9] Building model registry ...", flush=True)
    model_registry = build_model_registry(mlflow_lookup)

    print("[6/9] Building CQR corrections + calibration summary ...", flush=True)
    cqr_corrections = build_cqr_corrections()
    calibration_summary = build_calibration_summary()

    print("[7/9] Building risk tables ...", flush=True)
    risk, store_summary, category_summary = build_risk_tables(forecasts)

    print("[8/9] Inserting into PostgreSQL ...", flush=True)
    insert_dataframe("forecast_runs", forecast_runs, forecast_runs.columns.tolist())
    _forecasts_columns = {
        "forecast_id", "run_id", "forecast_origin_week", "store_id", "item_id", "dept_id", "cat_id",
        "horizon_weeks", "split", "q50", "q90", "q95",
        "lower_90_cqr", "upper_90_cqr", "lower_95_cqr", "upper_95_cqr", "cqr_qhat", "cqr95_qhat",
        "sell_price", "q50_value", "upper_90_cqr_value", "upper_95_cqr_value", "value_exposure",
        "calibrated_90_upside_value_exposure", "calibrated_95_upside_value_exposure",
        "demand_segment", "zero_share_segment", "review_needed", "review_reason", "created_at",
    }
    insert_dataframe(
        "forecasts",
        forecasts[[c for c in forecasts.columns if c in _forecasts_columns]],
        [c for c in forecasts.columns if c in _forecasts_columns],
    )
    insert_dataframe("actuals", actuals, actuals.columns.tolist())
    insert_dataframe("forecast_metrics", metrics, metrics.columns.tolist())
    item_columns = [
        "run_id", "forecast_origin_week", "item_id", "store_id", "cat_id", "dept_id", "split", "horizon",
        "sell_price_at_origin", "q50", "lower_90_cqr_h4", "upper_90_cqr_h4", "lower_95_cqr_h4",
        "upper_95_cqr_h4", "q50_value_h4", "upper_90_cqr_value_h4", "upper_95_cqr_value_h4",
        "calibrated_90_upside_unit_exposure_h4", "calibrated_95_upside_unit_exposure_h4",
        "calibrated_90_upside_value_exposure_h4", "calibrated_95_upside_value_exposure_h4",
        "demand_segment", "zero_share_segment", "review_needed", "review_reason", "target_known",
        "actual_cumulative_demand", "created_at",
    ]
    insert_dataframe("forecast_item_store", forecast_item_store, item_columns)
    insert_dataframe("model_registry", model_registry, model_registry.columns.tolist())
    insert_dataframe("cqr_corrections", cqr_corrections, cqr_corrections.columns.tolist())
    insert_dataframe("calibration_summary", calibration_summary, calibration_summary.columns.tolist())
    insert_dataframe(
        "forecast_risk_scores",
        risk,
        [
            "run_id", "forecast_origin_week", "horizon", "item_id", "store_id", "priority_score",
            "priority_rank_portfolio", "priority_rank_store", "priority_rank_category", "primary_reason",
            "reason_codes", "calibration_risk_flag", "created_at",
        ],
    )
    insert_dataframe("store_risk_summary", store_summary, store_summary.columns.tolist())
    insert_dataframe("category_risk_summary", category_summary, category_summary.columns.tolist())

    print(f"[9/9] All done in {time.time() - t_total:.1f}s", flush=True)


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Load dashboard/model artifacts into the serving database.")
    parser.add_argument("--no-reset", action="store_true", help="Do not recreate the serving schema before loading.")
    parser.add_argument("--no-mlflow", action="store_true", help="Skip MLflow artifact import/logging.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    insert_all(reset_schema=not args.no_reset, log_mlflow=not args.no_mlflow)
    print("Loaded demand-risk artifacts into Postgres.")


if __name__ == "__main__":
    main()
