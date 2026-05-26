from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import requests

try:
    import streamlit as st
except ImportError:  # pragma: no cover - used by lightweight CLI/test environments
    class _NoStreamlitCache:
        @staticmethod
        def cache_data(**_kwargs):
            def decorator(func):
                return func

            return decorator

    st = _NoStreamlitCache()

from src.storage.db import PROJECT_ROOT


REAL_DASHBOARD_DIR = PROJECT_ROOT / "artifacts" / "m5_demand_planning" / "dashboard"
REAL_SLICES_DIR = REAL_DASHBOARD_DIR / "slices"
API_BASE_URL = os.getenv("API_BASE_URL", "").rstrip("/")
API_TIMEOUT_SECONDS = float(os.getenv("API_TIMEOUT_SECONDS", "10"))
ALLOWED_TABLES = {"forecasts", "actuals", "forecast_metrics", "historical_weekly_demand", "forecast_runs"}
REQUIRED_FORECAST_COLUMNS = {
    "forecast_origin_week",
    "store_id",
    "item_id",
    "horizon_weeks",
    "q50",
    "q90",
    "q95",
}
HISTORY_COLUMNS = ["store_id", "item_id", "week_offset", "weekly_demand", "week_start_date"]
METRICS_COLUMNS = [
    "metric_id",
    "forecast_origin_week",
    "store_id",
    "horizon_weeks",
    "split",
    "segment_type",
    "segment_value",
    "pinball_q50",
    "pinball_q90",
    "pinball_q95",
    "q90_coverage",
    "q95_coverage",
    "interval_90_cqr_coverage",
    "interval_95_cqr_coverage",
    "bias",
    "baseline_pinball_q90",
    "evaluated_at",
]


def _real_csv_path(name: str) -> Path:
    return REAL_DASHBOARD_DIR / f"{name}.csv"


def _read_csv_table(name: str) -> pd.DataFrame:
    real_path = _real_csv_path(name)
    if real_path.exists():
        return pd.read_csv(real_path)
    raise FileNotFoundError(f"Missing required dashboard artifact: {real_path}")


def _slice_paths(origin_week: int, horizon: int) -> tuple[Path, Path]:
    forecast_path = REAL_SLICES_DIR / f"forecasts_w{int(origin_week)}_h{int(horizon)}.csv"
    actual_path = REAL_SLICES_DIR / f"actuals_w{int(origin_week)}_h{int(horizon)}.csv"
    return forecast_path, actual_path


def dashboard_artifact_version() -> str:
    tracked_files = [
        REAL_DASHBOARD_DIR / "forecasts.csv",
        REAL_DASHBOARD_DIR / "actuals.csv",
        REAL_DASHBOARD_DIR / "forecast_metrics.csv",
        REAL_DASHBOARD_DIR / "forecast_index.csv",
        REAL_DASHBOARD_DIR / "weekly_value_backtest.csv",
        REAL_DASHBOARD_DIR / "dashboard_metadata.json",
    ]
    parts = []
    for path in tracked_files:
        if path.exists():
            stat = path.stat()
            parts.append(f"{path.name}:{stat.st_mtime_ns}:{stat.st_size}")
    return "|".join(parts)


def data_source_label() -> str:
    if API_BASE_URL:
        return f"FastAPI serving layer: {API_BASE_URL} with CSV fallback"
    return f"Real CSV artifacts: {REAL_DASHBOARD_DIR}"


def _read_api_table(name: str) -> pd.DataFrame | None:
    if not API_BASE_URL:
        return None
    try:
        response = requests.get(f"{API_BASE_URL}/dashboard/tables/{name}", timeout=API_TIMEOUT_SECONDS)
        response.raise_for_status()
        payload = response.json()
        return pd.DataFrame(payload.get("records", payload))
    except Exception:
        return None


def _validate_table_name(name: str) -> None:
    if name not in ALLOWED_TABLES:
        raise ValueError(f"Unknown dashboard table: {name}")


def _validate_forecast_schema(forecasts: pd.DataFrame) -> None:
    missing = REQUIRED_FORECAST_COLUMNS - set(forecasts.columns)
    if missing:
        raise ValueError(f"Forecast data missing required columns: {sorted(missing)}")


def _to_bool_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().isin(["true", "1", "yes"])


@st.cache_data(show_spinner=False)
def load_table(name: str, artifact_version: str | None = None) -> pd.DataFrame:
    _validate_table_name(name)
    api_table = _read_api_table(name)
    if api_table is not None:
        return api_table
    return _read_csv_table(name)


@st.cache_data(show_spinner=False)
def load_forecast_options() -> pd.DataFrame:
    artifact_version = dashboard_artifact_version()
    index_path = REAL_DASHBOARD_DIR / "forecast_index.csv"
    if index_path.exists():
        return pd.read_csv(index_path)
    forecasts = load_table("forecasts", artifact_version)
    return (
        forecasts.groupby(["forecast_origin_week", "horizon_weeks"], as_index=False)
        .size()
        .rename(columns={"size": "forecast_rows"})
    )


@st.cache_data(show_spinner=False)
def load_forecast_view(origin_week: int | None = None, horizon: int | None = None) -> pd.DataFrame:
    artifact_version = dashboard_artifact_version()
    if origin_week is not None and horizon is not None:
        forecast_path, actual_path = _slice_paths(origin_week, horizon)
        if forecast_path.exists() and actual_path.exists():
            forecasts = pd.read_csv(forecast_path)
            actuals = pd.read_csv(actual_path)
        else:
            forecasts = load_table("forecasts", artifact_version)
            actuals = load_table("actuals", artifact_version)
            forecasts = forecasts[
                (forecasts["forecast_origin_week"] == origin_week)
                & (forecasts["horizon_weeks"] == horizon)
            ]
            actuals = actuals[
                (actuals["forecast_origin_week"] == origin_week)
                & (actuals["horizon_weeks"] == horizon)
            ]
    else:
        forecasts = load_table("forecasts", artifact_version)
        actuals = load_table("actuals", artifact_version)
    _validate_forecast_schema(forecasts)
    actual_columns = [
        column
        for column in [
            "forecast_origin_week",
            "store_id",
            "item_id",
            "horizon_weeks",
            "actual_cumulative_demand",
            "actual_value",
        ]
        if column in actuals.columns
    ]
    data = forecasts.merge(
        actuals[actual_columns],
        on=["forecast_origin_week", "store_id", "item_id", "horizon_weeks"],
        how="left",
    )
    options = load_forecast_options()
    date_columns = [
        "forecast_origin_week",
        "horizon_weeks",
        "origin_week_start",
        "origin_week_end",
        "target_period_start",
        "target_period_end",
    ]
    if set(date_columns).issubset(options.columns):
        data = data.merge(options[date_columns].drop_duplicates(), on=["forecast_origin_week", "horizon_weeks"], how="left")
    else:
        data["origin_week_start"] = pd.NA
        data["origin_week_end"] = pd.NA
        data["target_period_start"] = pd.NA
        data["target_period_end"] = pd.NA
    for column in [
        "q50",
        "q90",
        "q95",
        "sell_price",
        "q50_value",
        "q90_value",
        "q95_value",
        "unit_uncertainty",
        "q90_upside_unit_buffer",
        "q95_stress_unit_exposure",
        "q95_total_upside_unit_buffer",
        "calibrated_90_upside_unit_exposure",
        "calibrated_95_upside_unit_exposure",
        "lower_90_cqr",
        "upper_90_cqr",
        "lower_95_cqr",
        "upper_95_cqr",
        "upper_90_cqr_value",
        "upper_95_cqr_value",
        "value_exposure",
        "q90_upside_value_exposure",
        "q95_stress_value_exposure",
        "calibrated_90_upside_value_exposure",
        "calibrated_95_upside_value_exposure",
        "actual_cumulative_demand",
        "actual_value",
    ]:
        if column in data:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    if "sell_price" not in data:
        data["sell_price"] = pd.NA
    data["has_sell_price"] = data["sell_price"].notna()
    computed_unit_uncertainty = (
        data["upper_90_cqr"] - data["q50"]
        if "upper_90_cqr" in data
        else data["q90"] - data["q50"]
    ).clip(lower=0)
    computed_95_upside_units = (
        data["upper_95_cqr"] - data["q50"]
        if "upper_95_cqr" in data
        else data["q95"] - data["q50"]
    ).clip(lower=0)
    if "calibrated_90_upside_unit_exposure" not in data:
        data["calibrated_90_upside_unit_exposure"] = computed_unit_uncertainty
    else:
        data["calibrated_90_upside_unit_exposure"] = data["calibrated_90_upside_unit_exposure"].fillna(computed_unit_uncertainty)
    if "calibrated_95_upside_unit_exposure" not in data:
        data["calibrated_95_upside_unit_exposure"] = computed_95_upside_units
    else:
        data["calibrated_95_upside_unit_exposure"] = data["calibrated_95_upside_unit_exposure"].fillna(computed_95_upside_units)
    if "unit_uncertainty" not in data:
        data["unit_uncertainty"] = data["calibrated_90_upside_unit_exposure"]
    else:
        data["unit_uncertainty"] = data["unit_uncertainty"].fillna(data["calibrated_90_upside_unit_exposure"])
    data["q90_upside_unit_buffer"] = data["unit_uncertainty"]
    computed_stress_units = (
        data["calibrated_95_upside_unit_exposure"] - data["calibrated_90_upside_unit_exposure"]
    ).clip(lower=0)
    if "q95_stress_unit_exposure" not in data:
        data["q95_stress_unit_exposure"] = computed_stress_units
    else:
        data["q95_stress_unit_exposure"] = data["q95_stress_unit_exposure"].fillna(computed_stress_units)
    data["q95_total_upside_unit_buffer"] = data["calibrated_95_upside_unit_exposure"]
    data["demand_uncertainty_buffer"] = data["unit_uncertainty"]
    data["extreme_demand_uncertainty_buffer"] = data["q95_total_upside_unit_buffer"]
    for quantile in ["q50", "q90", "q95"]:
        value_column = f"{quantile}_value"
        computed_value = data[quantile] * data["sell_price"]
        if value_column not in data:
            data[value_column] = computed_value
        else:
            data[value_column] = data[value_column].fillna(computed_value)
    if "upper_90_cqr_value" not in data and "upper_90_cqr" in data:
        data["upper_90_cqr_value"] = data["upper_90_cqr"] * data["sell_price"]
    if "upper_95_cqr_value" not in data and "upper_95_cqr" in data:
        data["upper_95_cqr_value"] = data["upper_95_cqr"] * data["sell_price"]
    computed_value_exposure = data["calibrated_90_upside_unit_exposure"] * data["sell_price"]
    computed_95_value_exposure = data["calibrated_95_upside_unit_exposure"] * data["sell_price"]
    if "calibrated_90_upside_value_exposure" not in data:
        data["calibrated_90_upside_value_exposure"] = computed_value_exposure
    else:
        data["calibrated_90_upside_value_exposure"] = data["calibrated_90_upside_value_exposure"].fillna(computed_value_exposure)
    if "calibrated_95_upside_value_exposure" not in data:
        data["calibrated_95_upside_value_exposure"] = computed_95_value_exposure
    else:
        data["calibrated_95_upside_value_exposure"] = data["calibrated_95_upside_value_exposure"].fillna(computed_95_value_exposure)
    if "value_exposure" not in data:
        data["value_exposure"] = data["calibrated_90_upside_value_exposure"]
    else:
        data["value_exposure"] = data["value_exposure"].fillna(data["calibrated_90_upside_value_exposure"])
    data["q90_upside_value_exposure"] = data["value_exposure"]
    computed_stress_value = data["q95_stress_unit_exposure"] * data["sell_price"]
    if "q95_stress_value_exposure" not in data:
        data["q95_stress_value_exposure"] = computed_stress_value
    else:
        data["q95_stress_value_exposure"] = data["q95_stress_value_exposure"].fillna(computed_stress_value)
    if "actual_cumulative_demand" not in data:
        data["actual_cumulative_demand"] = pd.NA
    computed_actual_value = data["actual_cumulative_demand"] * data["sell_price"]
    if "actual_value" not in data:
        data["actual_value"] = computed_actual_value
    else:
        data["actual_value"] = data["actual_value"].fillna(computed_actual_value)
    for column in ["review_unit_flag", "review_value_exposure_flag", "review_total_value_flag", "review_intermittent_flag"]:
        if column not in data:
            data[column] = False
        data[column] = _to_bool_series(data[column])
    if "review_needed" not in data:
        data["review_needed"] = data[["review_unit_flag", "review_value_exposure_flag", "review_total_value_flag", "review_intermittent_flag"]].any(axis=1)
    else:
        data["review_needed"] = _to_bool_series(data["review_needed"])
    if "review_reason" not in data:
        reasons = pd.DataFrame(
            {
                "High value exposure": data["review_value_exposure_flag"],
                "High unit uncertainty": data["review_unit_flag"],
                "High total value at stake": data["review_total_value_flag"],
                "Intermittent demand": data["review_intermittent_flag"],
            }
        )
        data["review_reason"] = reasons.apply(
            lambda row: "; ".join(label for label, selected in row.items() if selected),
            axis=1,
        )
    else:
        data["review_reason"] = data["review_reason"].fillna("")
    data["quantile_crossing"] = (data["q50"] > data["q90"]) | (data["q90"] > data["q95"])
    crossing_count = int(data["quantile_crossing"].sum())
    if crossing_count:
        print(f"Warning: {crossing_count} rows have quantile crossing.")
    return data


@st.cache_data(show_spinner=False)
def load_weekly_value_backtest() -> pd.DataFrame:
    path = _real_csv_path("weekly_value_backtest")
    if not path.exists():
        return pd.DataFrame()
    weekly = pd.read_csv(path)
    numeric_columns = [
        "forecast_origin_week",
        "horizon_weeks",
        "actual_realized_value",
        "baseline_expected_value",
        "total_q90_value_at_stake",
        "total_q95_value_at_stake",
        "total_upper_90_cqr_value_at_stake",
        "total_upper_95_cqr_value_at_stake",
        "q90_upside_value_exposure",
        "q95_stress_value_exposure",
        "calibrated_90_upside_value_exposure",
        "calibrated_95_upside_value_exposure",
        "actual_realized_units",
        "baseline_expected_units",
        "total_q90_units_at_stake",
        "total_q95_units_at_stake",
        "q90_upside_unit_buffer",
        "q95_stress_unit_exposure",
        "calibrated_90_upside_unit_exposure",
        "calibrated_95_upside_unit_exposure",
        "n_item_store_rows",
        "q50_value_error",
        "q90_headroom",
        "q95_headroom",
    ]
    for column in numeric_columns:
        if column in weekly:
            weekly[column] = pd.to_numeric(weekly[column], errors="coerce")
    for column in ["covered_by_q90", "covered_by_q95"]:
        if column in weekly:
            weekly[column] = weekly[column].astype(str).str.lower().isin(["true", "1", "yes"])
    return weekly


@st.cache_data(show_spinner=False)
def load_metrics() -> pd.DataFrame:
    metrics = load_table("forecast_metrics", dashboard_artifact_version())
    if metrics.empty:
        return pd.DataFrame(columns=METRICS_COLUMNS)
    for column in METRICS_COLUMNS:
        if column not in metrics.columns:
            metrics[column] = pd.NA
    numeric_columns = [
        "forecast_origin_week",
        "horizon_weeks",
        "pinball_q50",
        "pinball_q90",
        "pinball_q95",
        "q90_coverage",
        "q95_coverage",
        "interval_90_cqr_coverage",
        "interval_95_cqr_coverage",
        "bias",
        "baseline_pinball_q90",
    ]
    for column in numeric_columns:
        if column in metrics:
            metrics[column] = pd.to_numeric(metrics[column], errors="coerce")
    return metrics[METRICS_COLUMNS]


@st.cache_data(show_spinner=False)
def load_history() -> pd.DataFrame:
    try:
        history = load_table("historical_weekly_demand", dashboard_artifact_version())
    except FileNotFoundError:
        print("No historical_weekly_demand artifact is available; SKU history chart will be empty.")
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    if history.empty:
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    missing_columns = [column for column in HISTORY_COLUMNS if column not in history.columns]
    for column in missing_columns:
        history[column] = pd.NA
    history["weekly_demand"] = pd.to_numeric(history["weekly_demand"], errors="coerce")
    history["week_offset"] = pd.to_numeric(history["week_offset"], errors="coerce")
    return history[HISTORY_COLUMNS]


def format_units(value: float) -> str:
    return f"{value:,.0f}"


def format_currency(value: float) -> str:
    if pd.isna(value):
        return "n/a"
    return f"${value:,.0f}"


def comparison_label(actual: float, expected: float, tolerance: float = 0.05) -> str:
    if pd.isna(actual) or pd.isna(expected):
        return "n/a"
    if expected == 0:
        if actual == 0:
            return "Close to expected"
        return "Above expected"
    relative_gap = (actual - expected) / abs(expected)
    if relative_gap < -tolerance:
        return "Below expected"
    if relative_gap > tolerance:
        return "Above expected"
    return "Close to expected"


coverage_label = comparison_label
