from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from uuid import NAMESPACE_DNS, uuid5

import pandas as pd

from src.artifacts.validation import ARTIFACT_DIR
from src.evaluation.compute_metrics import compute_forecast_metrics
from src.storage.db import PROJECT_ROOT


DASHBOARD_DIR = ARTIFACT_DIR / "dashboard"
ARTIFACTS_ROOT = PROJECT_ROOT / "artifacts"
RUN_ID = "m5_store_lgb_dynamic_forecast_artifacts"
MODEL_VERSION = "m5-store-lgb-dynamic-h4"
CALENDAR_PATH = PROJECT_ROOT / "m5-forecasting-accuracy" / "calendar.csv"
SELL_PRICES_PATH = PROJECT_ROOT / "m5-forecasting-accuracy" / "sell_prices.csv"
TRAIN_ORIGIN_START = 11101
TRAIN_ORIGIN_END = 11438
CALIBRATION_ORIGIN_START = 11439
CALIBRATION_ORIGIN_END = 11538
TEST_ORIGIN_START = 11539
TEST_ORIGIN_END = 11608
KEY_COLUMNS = ["store_id", "item_id", "forecast_origin_week", "horizon_weeks"]
ENRICHMENT_COLUMNS = [
    "cat_id",
    "dept_id",
    "state_id",
    "demand_segment",
    "segment",
    "zero_share_segment",
    "sell_price",
    "target",
    "actual_cumulative_demand",
    "target_known",
]
PREDICTION_VALUE_RE = re.compile(
    r"^(raw_q\d+|final_q\d+|q\d+|lower_\d+(_raw|_cqr)?|upper_\d+(_raw|_cqr)?|"
    r"cqr.*qhat|.*interval.*width)$"
)


def stable_id(prefix: str, *parts: object) -> str:
    key = ":".join(str(part) for part in parts)
    return f"{prefix}_{uuid5(NAMESPACE_DNS, key).hex[:16]}"


def compact_ids(frame: pd.DataFrame, prefix: str) -> pd.Series:
    return (
        prefix
        + "_"
        + frame["forecast_origin_week"].astype(str)
        + "_"
        + frame["store_id"].astype(str)
        + "_"
        + frame["item_id"].astype(str)
        + "_h"
        + frame["horizon_weeks"].astype(str)
    )


def assign_split(origin_week: object) -> str:
    if pd.isna(origin_week):
        return "gap_or_unused"
    week = int(origin_week)
    if TRAIN_ORIGIN_START <= week <= TRAIN_ORIGIN_END:
        return "train"
    if CALIBRATION_ORIGIN_START <= week <= CALIBRATION_ORIGIN_END:
        return "calibration"
    if TEST_ORIGIN_START <= week <= TEST_ORIGIN_END:
        return "test"
    return "gap_or_unused"


def add_split_column(frame: pd.DataFrame) -> pd.DataFrame:
    enriched = frame.copy()
    enriched["split"] = enriched["forecast_origin_week"].apply(assign_split)
    return enriched


def load_origin_prices(origin_weeks: pd.Series, price_path: Path = SELL_PRICES_PATH) -> pd.DataFrame:
    columns = ["store_id", "item_id", "wm_yr_wk", "sell_price"]
    if not price_path.exists():
        return pd.DataFrame(columns=["store_id", "item_id", "forecast_origin_week", "sell_price"])
    prices = pd.read_csv(price_path, usecols=columns)
    prices = prices[prices["wm_yr_wk"].isin(origin_weeks.dropna().astype(int).unique())]
    return prices.rename(columns={"wm_yr_wk": "forecast_origin_week"})


def add_value_features(forecasts: pd.DataFrame, prices: pd.DataFrame | None = None) -> pd.DataFrame:
    enriched = forecasts.copy()
    if prices is not None and not prices.empty:
        existing_price = enriched["sell_price"] if "sell_price" in enriched.columns else None
        enriched = enriched.merge(
            prices[["store_id", "item_id", "forecast_origin_week", "sell_price"]],
            on=["store_id", "item_id", "forecast_origin_week"],
            how="left",
            suffixes=("", "_origin"),
        )
        if existing_price is not None:
            enriched["sell_price"] = existing_price.combine_first(enriched["sell_price_origin"])
            enriched.drop(columns=["sell_price_origin"], inplace=True)
    elif "sell_price" not in enriched.columns:
        enriched["sell_price"] = pd.NA
    enriched["sell_price"] = pd.to_numeric(enriched["sell_price"], errors="coerce")
    enriched["has_sell_price"] = enriched["sell_price"].notna()
    raw_90_upside_units = enriched["q90"] - enriched["q50"]
    raw_95_upside_units = enriched["q95"] - enriched["q50"]
    if "upper_90_cqr" in enriched:
        enriched["calibrated_90_upside_unit_exposure"] = (enriched["upper_90_cqr"] - enriched["q50"]).clip(lower=0)
    else:
        enriched["calibrated_90_upside_unit_exposure"] = raw_90_upside_units.clip(lower=0)
    if "upper_95_cqr" in enriched:
        enriched["calibrated_95_upside_unit_exposure"] = (enriched["upper_95_cqr"] - enriched["q50"]).clip(lower=0)
    else:
        enriched["calibrated_95_upside_unit_exposure"] = raw_95_upside_units.clip(lower=0)
    enriched["unit_uncertainty"] = enriched["calibrated_90_upside_unit_exposure"]
    enriched["q90_upside_unit_buffer"] = enriched["calibrated_90_upside_unit_exposure"]
    enriched["q95_stress_unit_exposure"] = (
        enriched["calibrated_95_upside_unit_exposure"] - enriched["calibrated_90_upside_unit_exposure"]
    ).clip(lower=0)
    enriched["q95_total_upside_unit_buffer"] = enriched["calibrated_95_upside_unit_exposure"]
    enriched["q50_value"] = enriched["q50"] * enriched["sell_price"]
    enriched["q90_value"] = enriched["q90"] * enriched["sell_price"]
    enriched["q95_value"] = enriched["q95"] * enriched["sell_price"]
    if "upper_90_cqr" in enriched:
        enriched["upper_90_cqr_value"] = enriched["upper_90_cqr"] * enriched["sell_price"]
    if "upper_95_cqr" in enriched:
        enriched["upper_95_cqr_value"] = enriched["upper_95_cqr"] * enriched["sell_price"]
    enriched["calibrated_90_upside_value_exposure"] = (
        enriched["calibrated_90_upside_unit_exposure"] * enriched["sell_price"]
    )
    enriched["calibrated_95_upside_value_exposure"] = (
        enriched["calibrated_95_upside_unit_exposure"] * enriched["sell_price"]
    )
    enriched["value_exposure"] = enriched["calibrated_90_upside_value_exposure"]
    enriched["q90_upside_value_exposure"] = enriched["value_exposure"]
    enriched["q95_stress_value_exposure"] = enriched["q95_stress_unit_exposure"] * enriched["sell_price"]
    return enriched


def add_review_flags(forecasts: pd.DataFrame) -> pd.DataFrame:
    flagged = forecasts.copy()
    groups = flagged.groupby(["forecast_origin_week", "horizon_weeks"], sort=False)
    unit_threshold = groups["unit_uncertainty"].transform(lambda values: values.quantile(0.90))
    value_threshold = groups["value_exposure"].transform(lambda values: values.quantile(0.90))
    total_value_column = "upper_90_cqr_value" if "upper_90_cqr_value" in flagged.columns else "q90_value"
    total_value_threshold = groups[total_value_column].transform(lambda values: values.quantile(0.90))
    high_zero = flagged["zero_share_segment"].astype(str).str.contains("high", case=False, na=False)
    flagged["review_unit_flag"] = flagged["unit_uncertainty"] >= unit_threshold
    flagged["review_value_exposure_flag"] = flagged["value_exposure"] >= value_threshold
    flagged["review_total_value_flag"] = flagged[total_value_column] >= total_value_threshold
    flagged["review_intermittent_flag"] = high_zero
    flagged["review_needed"] = flagged["review_value_exposure_flag"]
    reason_parts = pd.DataFrame(
        {
            "High value exposure": flagged["review_value_exposure_flag"],
            "High unit uncertainty": flagged["review_unit_flag"],
            "High total value at stake": flagged["review_total_value_flag"],
            "Intermittent demand": flagged["review_intermittent_flag"],
        }
    )
    flagged["review_reason"] = reason_parts.apply(
        lambda row: "; ".join(label for label, is_selected in row.items() if is_selected),
        axis=1,
    )
    return flagged


def build_forecasts(predictions: pd.DataFrame, prices: pd.DataFrame | None = None) -> pd.DataFrame:
    source = predictions.copy()
    if "horizon" in source.columns and "horizon_weeks" in source.columns:
        source.drop(columns=["horizon"], inplace=True)
    if "segment" in source.columns and "demand_segment" in source.columns:
        source.drop(columns=["segment"], inplace=True)
    if "forecast_origin_week" not in source.columns and "wm_yr_wk" in source.columns:
        source["forecast_origin_week"] = source["wm_yr_wk"]
    if "horizon_weeks" not in source.columns and "horizon" in source.columns:
        source["horizon_weeks"] = source["horizon"]
    if "demand_segment" not in source.columns and "segment" in source.columns:
        source["demand_segment"] = source["segment"]
    for quantile in ["q50", "q90", "q95"]:
        final_column = f"final_{quantile}"
        raw_column = f"raw_{quantile}"
        if quantile not in source.columns and final_column in source.columns:
            source[quantile] = source[final_column]
        elif quantile not in source.columns and raw_column in source.columns:
            source[quantile] = source[raw_column]
    forecasts = source.copy()
    forecasts = add_split_column(forecasts)
    forecasts = add_value_features(forecasts, prices)
    forecasts = add_review_flags(forecasts)
    forecasts["run_id"] = RUN_ID
    forecasts["forecast_id"] = compact_ids(forecasts, "fcst")
    forecasts["created_at"] = pd.Timestamp.utcnow().isoformat()
    columns = [
        "forecast_id",
        "run_id",
        "forecast_origin_week",
        "store_id",
        "item_id",
        "dept_id",
        "cat_id",
        "horizon_weeks",
        "split",
        "q50",
        "q90",
        "q95",
        "sell_price",
        "has_sell_price",
        "q50_value",
        "q90_value",
        "q95_value",
        "unit_uncertainty",
        "q90_upside_unit_buffer",
        "q95_stress_unit_exposure",
        "q95_total_upside_unit_buffer",
        "calibrated_90_upside_unit_exposure",
        "calibrated_95_upside_unit_exposure",
        "value_exposure",
        "q90_upside_value_exposure",
        "q95_stress_value_exposure",
        "calibrated_90_upside_value_exposure",
        "calibrated_95_upside_value_exposure",
        "demand_segment",
        "zero_share_segment",
        "review_unit_flag",
        "review_value_exposure_flag",
        "review_total_value_flag",
        "review_intermittent_flag",
        "review_needed",
        "review_reason",
        "created_at",
    ]
    optional_columns = [
        "raw_q025",
        "raw_q05",
        "raw_q50",
        "raw_q90",
        "raw_q95",
        "raw_q975",
        "final_q05",
        "final_q50",
        "final_q90",
        "final_q95",
        "cqr_qhat",
        "lower_90_cqr",
        "upper_90_cqr",
        "lower_90_raw",
        "upper_90_raw",
        "cqr95_qhat",
        "lower_95_cqr",
        "upper_95_cqr",
        "upper_90_cqr_value",
        "upper_95_cqr_value",
    ]
    columns.extend(column for column in optional_columns if column in forecasts.columns)
    return forecasts[columns]


def build_actuals(predictions: pd.DataFrame, prices: pd.DataFrame | None = None) -> pd.DataFrame:
    source = predictions.copy()
    if "horizon" in source.columns and "horizon_weeks" in source.columns:
        source.drop(columns=["horizon"], inplace=True)
    if "target" in source.columns and "actual_cumulative_demand" in source.columns:
        source.drop(columns=["target"], inplace=True)
    actuals = source.rename(
        columns={
            "wm_yr_wk": "forecast_origin_week",
            "horizon": "horizon_weeks",
            "target": "actual_cumulative_demand",
        }
    ).copy()
    actuals = add_split_column(actuals)
    if prices is not None and not prices.empty:
        existing_price = actuals["sell_price"] if "sell_price" in actuals.columns else None
        actuals = actuals.merge(
            prices[["store_id", "item_id", "forecast_origin_week", "sell_price"]],
            on=["store_id", "item_id", "forecast_origin_week"],
            how="left",
            suffixes=("", "_origin"),
        )
        if existing_price is not None:
            actuals["sell_price"] = existing_price.combine_first(actuals["sell_price_origin"])
            actuals.drop(columns=["sell_price_origin"], inplace=True)
    elif "sell_price" not in actuals.columns:
        actuals["sell_price"] = pd.NA
    actuals["sell_price"] = pd.to_numeric(actuals["sell_price"], errors="coerce")
    actuals["actual_value"] = actuals["actual_cumulative_demand"] * actuals["sell_price"]
    actuals["actual_id"] = compact_ids(actuals, "actual")
    actuals["created_at"] = pd.Timestamp.utcnow().isoformat()
    columns = [
        "actual_id",
        "forecast_origin_week",
        "store_id",
        "item_id",
        "horizon_weeks",
        "split",
        "actual_cumulative_demand",
        "sell_price",
        "actual_value",
        "created_at",
    ]
    return actuals[columns]


def build_weekly_value_summary(forecasts: pd.DataFrame, actuals: pd.DataFrame) -> pd.DataFrame:
    forecast_rows = forecasts.merge(
        actuals[["forecast_origin_week", "store_id", "item_id", "horizon_weeks", "actual_cumulative_demand", "actual_value"]],
        on=["forecast_origin_week", "store_id", "item_id", "horizon_weeks"],
        how="left",
    )
    fallback_columns = {
        "upper_90_cqr_value": "q90_value",
        "upper_95_cqr_value": "q95_value",
        "calibrated_90_upside_value_exposure": "value_exposure",
        "calibrated_95_upside_value_exposure": "q95_stress_value_exposure",
        "calibrated_90_upside_unit_exposure": "unit_uncertainty",
        "calibrated_95_upside_unit_exposure": "q95_stress_unit_exposure",
    }
    for target, fallback in fallback_columns.items():
        if target not in forecast_rows and fallback in forecast_rows:
            forecast_rows[target] = forecast_rows[fallback]
    weekly = (
        forecast_rows.groupby(["forecast_origin_week", "horizon_weeks"], as_index=False)
        .agg(
            actual_realized_value=("actual_value", "sum"),
            baseline_expected_value=("q50_value", "sum"),
            total_q90_value_at_stake=("q90_value", "sum"),
            total_q95_value_at_stake=("q95_value", "sum"),
            total_upper_90_cqr_value_at_stake=("upper_90_cqr_value", "sum"),
            total_upper_95_cqr_value_at_stake=("upper_95_cqr_value", "sum"),
            q90_upside_value_exposure=("value_exposure", "sum"),
            q95_stress_value_exposure=("q95_stress_value_exposure", "sum"),
            calibrated_90_upside_value_exposure=("calibrated_90_upside_value_exposure", "sum"),
            calibrated_95_upside_value_exposure=("calibrated_95_upside_value_exposure", "sum"),
            actual_realized_units=("actual_cumulative_demand", "sum"),
            baseline_expected_units=("q50", "sum"),
            total_q90_units_at_stake=("q90", "sum"),
            total_q95_units_at_stake=("q95", "sum"),
            calibrated_90_upside_unit_exposure=("calibrated_90_upside_unit_exposure", "sum"),
            calibrated_95_upside_unit_exposure=("calibrated_95_upside_unit_exposure", "sum"),
            q90_upside_unit_buffer=("unit_uncertainty", "sum"),
            q95_stress_unit_exposure=("q95_stress_unit_exposure", "sum"),
            n_item_store_rows=("item_id", "size"),
        )
    )
    weekly["q50_value_error"] = weekly["actual_realized_value"] - weekly["baseline_expected_value"]
    weekly["q90_headroom"] = weekly["total_upper_90_cqr_value_at_stake"] - weekly["actual_realized_value"]
    weekly["q95_headroom"] = weekly["total_upper_95_cqr_value_at_stake"] - weekly["actual_realized_value"]
    weekly["covered_by_q90"] = weekly["actual_realized_value"] <= weekly["total_upper_90_cqr_value_at_stake"]
    weekly["covered_by_q95"] = weekly["actual_realized_value"] <= weekly["total_upper_95_cqr_value_at_stake"]
    weekly = add_split_column(weekly)
    week_calendar = load_week_calendar()
    if not week_calendar.empty:
        weekly = weekly.merge(week_calendar, on="forecast_origin_week", how="left")
    weekly = add_target_periods(weekly)
    return weekly


def build_weekly_value_backtest(forecasts: pd.DataFrame, actuals: pd.DataFrame) -> pd.DataFrame:
    return build_weekly_value_summary(forecasts, actuals)


def build_forecast_runs(predictions: pd.DataFrame) -> pd.DataFrame:
    origin_column = "wm_yr_wk" if "wm_yr_wk" in predictions.columns else "forecast_origin_week"
    origin_weeks = predictions[origin_column]
    return pd.DataFrame(
        [
            {
                "run_id": RUN_ID,
                "forecast_origin_week": int(origin_weeks.max()),
                "created_at": pd.Timestamp.utcnow().isoformat(),
                "model_version": MODEL_VERSION,
                "notes": (
                    "Dashboard view generated dynamically from notebook prediction CSV artifacts. "
                    "Scenario quantiles use the final/raw quantile columns present in those files, "
                    "and CQR interval columns are carried separately when available. "
                    f"Includes historical forecast origins {int(origin_weeks.min())}-{int(origin_weeks.max())}."
                ),
            }
        ]
    )


def add_interval_coverage_metrics(metrics: pd.DataFrame, forecasts: pd.DataFrame, actuals: pd.DataFrame) -> pd.DataFrame:
    joined = forecasts.merge(
        actuals,
        on=["forecast_origin_week", "store_id", "item_id", "horizon_weeks"],
        how="inner",
    )
    interval_specs = [
        ("interval_90_cqr_coverage", "lower_90_cqr", "upper_90_cqr"),
        ("interval_95_cqr_coverage", "lower_95_cqr", "upper_95_cqr"),
    ]
    available_specs = [
        spec for spec in interval_specs if {spec[1], spec[2]}.issubset(joined.columns)
    ]
    if not available_specs:
        return metrics

    grouping_sets = [
        ("store", ["forecast_origin_week", "store_id", "horizon_weeks"]),
        ("demand_segment", ["forecast_origin_week", "store_id", "horizon_weeks", "demand_segment"]),
        ("zero_share_segment", ["forecast_origin_week", "store_id", "horizon_weeks", "zero_share_segment"]),
    ]
    rows = []
    for segment_type, group_columns in grouping_sets:
        for keys, group in joined.groupby(group_columns):
            if not isinstance(keys, tuple):
                keys = (keys,)
            row = dict(zip(group_columns, keys))
            row["segment_type"] = segment_type
            row["segment_value"] = row.get(segment_type, row["store_id"])
            actual = group["actual_cumulative_demand"].astype(float)
            for metric_name, lower_col, upper_col in available_specs:
                lower = group[lower_col].astype(float)
                upper = group[upper_col].astype(float)
                row[metric_name] = float(((actual >= lower) & (actual <= upper)).mean())
            rows.append(row)

    interval_metrics = pd.DataFrame(rows)
    merge_keys = ["forecast_origin_week", "store_id", "horizon_weeks", "segment_type", "segment_value"]
    return metrics.merge(interval_metrics, on=merge_keys, how="left")


def build_metrics(forecasts: pd.DataFrame, actuals: pd.DataFrame) -> pd.DataFrame:
    metrics = compute_forecast_metrics(forecasts, actuals)
    metrics = add_interval_coverage_metrics(metrics, forecasts, actuals)
    metrics = add_split_column(metrics)
    metrics["metric_id"] = [
        stable_id("metric", row.forecast_origin_week, row.store_id, row.horizon_weeks, row.segment_type, row.segment_value)
        for row in metrics[
            ["forecast_origin_week", "store_id", "horizon_weeks", "segment_type", "segment_value"]
        ].itertuples(index=False)
    ]
    metrics["baseline_pinball_q90"] = pd.NA
    metrics["evaluated_at"] = pd.Timestamp.utcnow().isoformat()
    columns = [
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
    return metrics[[column for column in columns if column in metrics.columns]]


def load_week_calendar(calendar_path: Path = CALENDAR_PATH) -> pd.DataFrame:
    if not calendar_path.exists():
        return pd.DataFrame(columns=["forecast_origin_week", "origin_week_start", "origin_week_end"])
    calendar = pd.read_csv(calendar_path, parse_dates=["date"])
    week_calendar = (
        calendar.groupby("wm_yr_wk")["date"]
        .agg(origin_week_start="min", origin_week_end="max")
        .reset_index()
        .rename(columns={"wm_yr_wk": "forecast_origin_week"})
    )
    week_calendar["origin_week_start"] = week_calendar["origin_week_start"].dt.date.astype(str)
    week_calendar["origin_week_end"] = week_calendar["origin_week_end"].dt.date.astype(str)
    return week_calendar


def add_target_periods(index: pd.DataFrame) -> pd.DataFrame:
    week_calendar = load_week_calendar()
    if week_calendar.empty:
        index["target_period_start"] = pd.NA
        index["target_period_end"] = pd.NA
        return index
    calendar = week_calendar.sort_values("forecast_origin_week").reset_index(drop=True)
    starts = calendar["origin_week_start"].tolist()
    ends = calendar["origin_week_end"].tolist()
    positions = {int(week): pos for pos, week in enumerate(calendar["forecast_origin_week"])}

    target_starts = []
    target_ends = []
    for row in index[["forecast_origin_week", "horizon_weeks"]].itertuples(index=False):
        pos = positions.get(int(row.forecast_origin_week))
        if pos is None or pos + int(row.horizon_weeks) >= len(calendar):
            target_starts.append(pd.NA)
            target_ends.append(pd.NA)
        else:
            target_starts.append(starts[pos + 1])
            target_ends.append(ends[pos + int(row.horizon_weeks)])
    index = index.copy()
    index["target_period_start"] = target_starts
    index["target_period_end"] = target_ends
    return index


def write_partitioned_slices(forecasts: pd.DataFrame, actuals: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    slices_dir = output_dir / "slices"
    slices_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for (origin_week, horizon), forecast_slice in forecasts.groupby(["forecast_origin_week", "horizon_weeks"], sort=True):
        actual_slice = actuals[
            (actuals["forecast_origin_week"] == origin_week)
            & (actuals["horizon_weeks"] == horizon)
        ]
        forecast_name = f"forecasts_w{int(origin_week)}_h{int(horizon)}.csv"
        actual_name = f"actuals_w{int(origin_week)}_h{int(horizon)}.csv"
        forecast_slice.to_csv(slices_dir / forecast_name, index=False)
        actual_slice.to_csv(slices_dir / actual_name, index=False)
        rows.append(
            {
                "forecast_origin_week": int(origin_week),
                "horizon_weeks": int(horizon),
                "split": assign_split(origin_week),
                "forecast_rows": len(forecast_slice),
                "actual_rows": len(actual_slice),
                "forecasts_file": f"slices/{forecast_name}",
                "actuals_file": f"slices/{actual_name}",
            }
        )
    index = pd.DataFrame(rows)
    week_calendar = load_week_calendar()
    if not week_calendar.empty:
        index = index.merge(week_calendar, on="forecast_origin_week", how="left")
    index = add_target_periods(index)
    return index


def require_file(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing required dashboard source artifact: {path}")
    return path


def standardize_prediction_keys(frame: pd.DataFrame) -> pd.DataFrame:
    standardized = frame.copy()
    if "forecast_origin_week" not in standardized.columns and "wm_yr_wk" in standardized.columns:
        standardized["forecast_origin_week"] = standardized["wm_yr_wk"]
    if "horizon_weeks" not in standardized.columns and "horizon" in standardized.columns:
        standardized["horizon_weeks"] = standardized["horizon"]
    missing = sorted(set(KEY_COLUMNS) - set(standardized.columns))
    if missing:
        raise ValueError(f"Prediction artifact is missing key columns: {missing}")
    return standardized


def is_prediction_value_column(column: str) -> bool:
    return bool(PREDICTION_VALUE_RE.match(column))


def discover_prediction_sources(split: str, artifact_dir: Path = ARTIFACT_DIR) -> list[Path]:
    candidates = [
        path
        for path in ARTIFACTS_ROOT.rglob(f"{split}_predictions*.csv")
        if "m5_demand_planningv1" not in path.parts
        and "dashboard" not in path.parts
        and path.name.startswith(f"{split}_predictions")
    ]

    def priority(path: Path) -> tuple[int, str]:
        if path == artifact_dir / f"{split}_predictions_cqr.csv":
            return (0, str(path))
        if path == artifact_dir / f"{split}_predictions.csv":
            return (1, str(path))
        return (2, str(path))

    return sorted(candidates, key=priority)


def merge_dynamic_prediction_artifacts(split: str, artifact_dir: Path = ARTIFACT_DIR) -> tuple[pd.DataFrame, list[str]]:
    sources = discover_prediction_sources(split, artifact_dir)
    if not sources:
        raise FileNotFoundError(f"No {split} prediction CSV artifacts found under {ARTIFACTS_ROOT}.")

    merged = standardize_prediction_keys(pd.read_csv(sources[0]))
    used_sources = [str(sources[0])]

    for source_path in sources[1:]:
        source = standardize_prediction_keys(pd.read_csv(source_path))
        dynamic_columns = [
            column
            for column in source.columns
            if column in KEY_COLUMNS
            or is_prediction_value_column(column)
            or (column in ENRICHMENT_COLUMNS and column not in merged.columns)
        ]
        new_columns = [
            column
            for column in dynamic_columns
            if column in KEY_COLUMNS or column not in merged.columns
        ]
        if set(new_columns) <= set(KEY_COLUMNS):
            continue
        merged = merged.merge(source[new_columns], on=KEY_COLUMNS, how="left", validate="one_to_one")
        used_sources.append(str(source_path))

    return merged, used_sources


def load_current_test_predictions(artifact_dir: Path = ARTIFACT_DIR) -> tuple[pd.DataFrame, list[str]]:
    return merge_dynamic_prediction_artifacts("test", artifact_dir)


def load_dashboard_metadata(artifact_dir: Path = ARTIFACT_DIR) -> dict[str, object]:
    metadata = {}
    metadata_paths = [
        path
        for path in ARTIFACTS_ROOT.rglob("*metadata.json")
        if "m5_demand_planningv1" not in path.parts and "dashboard" not in path.parts
    ]
    for path in sorted(metadata_paths):
        with path.open() as f:
            metadata[str(path.relative_to(PROJECT_ROOT))] = json.load(f)
    return metadata


def generate_dashboard_artifacts(
    artifact_dir: Path = ARTIFACT_DIR,
    output_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    output_dir = output_dir or artifact_dir / "dashboard"

    predictions, source_files = load_current_test_predictions(artifact_dir)
    origin_week_column = "wm_yr_wk" if "wm_yr_wk" in predictions.columns else "forecast_origin_week"
    prices = load_origin_prices(predictions[origin_week_column])
    forecasts = build_forecasts(predictions, prices)
    actuals = build_actuals(predictions, prices)
    forecast_runs = build_forecast_runs(predictions)
    forecast_metrics = build_metrics(forecasts, actuals)
    weekly_value_summary = build_weekly_value_summary(forecasts, actuals)

    tables = {
        "forecast_runs": forecast_runs,
        "forecasts": forecasts,
        "actuals": actuals,
        "forecast_metrics": forecast_metrics,
        "weekly_value_backtest": weekly_value_summary,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False)
    forecast_index = write_partitioned_slices(forecasts, actuals, output_dir)
    forecast_index.to_csv(output_dir / "forecast_index.csv", index=False)
    tables["forecast_index"] = forecast_index
    dashboard_metadata = load_dashboard_metadata(artifact_dir)
    dashboard_metadata.update(
        {
            "source_artifact_dir": str(artifact_dir),
            "source_prediction_files": source_files,
            "run_id": RUN_ID,
            "model_version": MODEL_VERSION,
            "quantile_loading": "dynamic_from_notebook_prediction_csv_columns",
            "generated_at": pd.Timestamp.utcnow().isoformat(),
        }
    )
    with (output_dir / "dashboard_metadata.json").open("w") as f:
        json.dump(dashboard_metadata, f, indent=2)
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate dashboard CSVs from trained M5 artifacts.")
    parser.add_argument("--artifact-dir", type=Path, default=ARTIFACT_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    tables = generate_dashboard_artifacts(args.artifact_dir, args.output_dir)
    output_dir = args.output_dir or args.artifact_dir / "dashboard"
    row_counts = ", ".join(f"{name}={len(frame):,}" for name, frame in tables.items())
    print(f"Wrote dashboard artifacts to {output_dir}: {row_counts}")


if __name__ == "__main__":
    main()
