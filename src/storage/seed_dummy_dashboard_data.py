from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid5, NAMESPACE_DNS

import numpy as np
import pandas as pd

from src.storage.db import PROJECT_ROOT, execute_many, run_sql_file


ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "dummy"
CREATE_TABLES_SQL = PROJECT_ROOT / "src" / "storage" / "create_tables.sql"


@dataclass(frozen=True)
class ItemProfile:
    item_id: str
    dept_id: str
    cat_id: str
    base_weekly_units: float
    volatility: float
    demand_segment: str
    zero_share_segment: str


ITEMS = [
    ItemProfile("FOODS_1_001", "FOODS_1", "FOODS", 86, 0.18, "fast", "low"),
    ItemProfile("FOODS_2_014", "FOODS_2", "FOODS", 55, 0.28, "medium", "medium"),
    ItemProfile("FOODS_3_090", "FOODS_3", "FOODS", 23, 0.42, "slow", "high"),
    ItemProfile("HOUSEHOLD_1_118", "HOUSEHOLD_1", "HOUSEHOLD", 32, 0.30, "medium", "medium"),
    ItemProfile("HOUSEHOLD_2_251", "HOUSEHOLD_2", "HOUSEHOLD", 13, 0.52, "slow", "high"),
    ItemProfile("HOBBIES_1_001", "HOBBIES_1", "HOBBIES", 9, 0.62, "slow", "high"),
    ItemProfile("HOBBIES_2_033", "HOBBIES_2", "HOBBIES", 19, 0.40, "medium", "medium"),
]

STORES = {
    "CA_1": 1.12,
    "CA_2": 0.96,
    "TX_1": 1.04,
    "WI_1": 0.88,
}

HORIZONS = [4, 8]
ORIGIN_WEEK = 11613


def stable_id(prefix: str, *parts: object) -> str:
    key = ":".join(str(part) for part in parts)
    return f"{prefix}_{uuid5(NAMESPACE_DNS, key).hex[:16]}"


def build_dummy_data() -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(42)
    run_rows = [
        {
            "run_id": "dummy_run_2026_04_24",
            "forecast_origin_week": ORIGIN_WEEK,
            "created_at": "2026-04-24T09:00:00Z",
            "model_version": "dummy-probabilistic-v1",
            "notes": "Realistic dummy records for dashboard development.",
        }
    ]
    forecast_rows = []
    actual_rows = []
    history_rows = []

    for store_id, store_multiplier in STORES.items():
        for item in ITEMS:
            weekly_level = item.base_weekly_units * store_multiplier
            seasonal = 1.0 + (0.08 if item.cat_id == "FOODS" and store_id.startswith("CA") else 0.0)
            for week_offset in range(-15, 1):
                history_rows.append(
                    {
                        "store_id": store_id,
                        "item_id": item.item_id,
                        "week_offset": week_offset,
                        "weekly_demand": max(0, round(rng.normal(weekly_level, weekly_level * item.volatility), 1)),
                    }
                )

            for horizon in HORIZONS:
                typical = weekly_level * horizon * seasonal
                uncertainty = typical * (0.14 + item.volatility * 0.48 + (0.05 if horizon == 8 else 0.0))
                q50 = round(max(1, rng.normal(typical, typical * 0.03)), 1)
                q90 = round(q50 + uncertainty, 1)
                q95 = round(q50 + uncertainty * 1.35, 1)
                review_needed = (q90 - q50) / max(q50, 1) >= 0.30 or item.zero_share_segment == "high"

                forecast_rows.append(
                    {
                        "forecast_id": stable_id("fcst", store_id, item.item_id, horizon),
                        "run_id": "dummy_run_2026_04_24",
                        "forecast_origin_week": ORIGIN_WEEK,
                        "store_id": store_id,
                        "item_id": item.item_id,
                        "dept_id": item.dept_id,
                        "cat_id": item.cat_id,
                        "horizon_weeks": horizon,
                        "q50": q50,
                        "q90": q90,
                        "q95": q95,
                        "demand_segment": item.demand_segment,
                        "zero_share_segment": item.zero_share_segment,
                        "review_needed": review_needed,
                        "created_at": "2026-04-24T09:00:00Z",
                    }
                )

                # Most, but not all, historical horizons have actual demand available.
                if not (store_id == "WI_1" and item.item_id.endswith("033") and horizon == 8):
                    actual = round(max(0, rng.normal(q50 * 1.04, max(q90 - q50, 1) * 0.55)), 1)
                    actual_rows.append(
                        {
                            "actual_id": stable_id("actual", store_id, item.item_id, horizon),
                            "forecast_origin_week": ORIGIN_WEEK,
                            "store_id": store_id,
                            "item_id": item.item_id,
                            "horizon_weeks": horizon,
                            "actual_cumulative_demand": actual,
                            "created_at": "2026-04-24T09:00:00Z",
                        }
                    )

    forecasts = pd.DataFrame(forecast_rows)
    actuals = pd.DataFrame(actual_rows)
    joined = forecasts.merge(
        actuals,
        on=["forecast_origin_week", "store_id", "item_id", "horizon_weeks"],
        how="left",
    )

    metric_rows = []
    for store_id in STORES:
        for horizon in HORIZONS:
            subset = joined[(joined["store_id"] == store_id) & (joined["horizon_weeks"] == horizon)]
            metric_rows.extend(build_metrics_for_group(subset, store_id, horizon, "store", store_id))
            for segment_type, column in [("demand_segment", "demand_segment"), ("zero_share_segment", "zero_share_segment")]:
                for value, segment_subset in subset.groupby(column):
                    metric_rows.extend(build_metrics_for_group(segment_subset, store_id, horizon, segment_type, value))

    summaries = [
        {
            "summary_id": stable_id("summary", "CA_1", 4),
            "forecast_origin_week": ORIGIN_WEEK,
            "store_id": "CA_1",
            "horizon_weeks": 4,
            "summary_type": "placeholder",
            "summary_text": "Forecast coverage is below the expected level for some higher-zero-share items. Review high-uncertainty SKUs before the next planning cycle.",
            "created_at": "2026-04-24T09:00:00Z",
        }
    ]

    return {
        "forecast_runs": pd.DataFrame(run_rows),
        "forecasts": forecasts,
        "actuals": actuals,
        "forecast_metrics": pd.DataFrame(metric_rows),
        "llm_summaries": pd.DataFrame(summaries),
        "historical_weekly_demand": pd.DataFrame(history_rows),
    }


def pinball(actual: pd.Series, prediction: pd.Series, quantile: float) -> float:
    diff = actual - prediction
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1) * diff)))


def build_metrics_for_group(
    data: pd.DataFrame,
    store_id: str,
    horizon: int,
    segment_type: str,
    segment_value: str,
) -> list[dict[str, object]]:
    available = data.dropna(subset=["actual_cumulative_demand"])
    if available.empty:
        return []
    actual = available["actual_cumulative_demand"].astype(float)
    q50 = available["q50"].astype(float)
    q90 = available["q90"].astype(float)
    q95 = available["q95"].astype(float)
    bias = float((q50 - actual).mean())
    return [
        {
            "metric_id": stable_id("metric", store_id, horizon, segment_type, segment_value),
            "forecast_origin_week": ORIGIN_WEEK,
            "store_id": store_id,
            "horizon_weeks": horizon,
            "segment_type": segment_type,
            "segment_value": segment_value,
            "pinball_q50": round(pinball(actual, q50, 0.50), 4),
            "pinball_q90": round(pinball(actual, q90, 0.90), 4),
            "pinball_q95": round(pinball(actual, q95, 0.95), 4),
            "q90_coverage": round(float((actual <= q90).mean()), 4),
            "q95_coverage": round(float((actual <= q95).mean()), 4),
            "bias": round(bias, 4),
            "baseline_pinball_q90": round(pinball(actual, q50 * 1.18, 0.90), 4),
            "evaluated_at": "2026-04-24T09:30:00Z",
        }
    ]


def write_csv_artifacts(tables: dict[str, pd.DataFrame]) -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(ARTIFACT_DIR / f"dummy_{name}.csv", index=False)


def insert_dataframe(table: str, frame: pd.DataFrame) -> None:
    columns = list(frame.columns)
    placeholders = ", ".join(["%s"] * len(columns))
    column_sql = ", ".join(columns)
    rows = [tuple(row) for row in frame.itertuples(index=False, name=None)]
    execute_many(f"INSERT INTO {table} ({column_sql}) VALUES ({placeholders})", rows)


def seed_database(tables: dict[str, pd.DataFrame], reset: bool) -> None:
    if reset:
        run_sql_file(CREATE_TABLES_SQL)
    for table in ["forecast_runs", "forecasts", "actuals", "forecast_metrics", "llm_summaries"]:
        insert_dataframe(table, tables[table])


def main() -> None:
    parser = argparse.ArgumentParser(description="Create realistic dummy dashboard data.")
    parser.add_argument("--reset", action="store_true", help="Drop and recreate Postgres tables before loading.")
    parser.add_argument("--csv-only", action="store_true", help="Only write CSV artifacts; skip Postgres.")
    args = parser.parse_args()

    tables = build_dummy_data()
    write_csv_artifacts(tables)
    if not args.csv_only:
        seed_database(tables, reset=args.reset)
    print(f"Wrote dummy data to {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
