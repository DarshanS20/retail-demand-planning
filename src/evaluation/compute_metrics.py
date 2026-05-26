from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def pinball_loss(actual: pd.Series, prediction: pd.Series, quantile: float) -> float:
    error = actual - prediction
    return float(np.mean(np.maximum(quantile * error, (quantile - 1) * error)))


def compute_forecast_metrics(forecasts: pd.DataFrame, actuals: pd.DataFrame) -> pd.DataFrame:
    joined = forecasts.merge(
        actuals,
        on=["forecast_origin_week", "store_id", "item_id", "horizon_weeks"],
        how="inner",
    )
    rows = []
    grouping_sets = [
        ("store", ["forecast_origin_week", "store_id", "horizon_weeks"]),
        ("demand_segment", ["forecast_origin_week", "store_id", "horizon_weeks", "demand_segment"]),
        ("zero_share_segment", ["forecast_origin_week", "store_id", "horizon_weeks", "zero_share_segment"]),
    ]
    for segment_type, group_columns in grouping_sets:
        for keys, group in joined.groupby(group_columns):
            if not isinstance(keys, tuple):
                keys = (keys,)
            key_map = dict(zip(group_columns, keys))
            actual = group["actual_cumulative_demand"].astype(float)
            row = {
                "forecast_origin_week": key_map["forecast_origin_week"],
                "store_id": key_map["store_id"],
                "horizon_weeks": key_map["horizon_weeks"],
                "segment_type": segment_type,
                "segment_value": key_map.get(segment_type, key_map["store_id"]),
                "pinball_q50": pinball_loss(actual, group["q50"].astype(float), 0.50),
                "pinball_q90": pinball_loss(actual, group["q90"].astype(float), 0.90),
                "pinball_q95": pinball_loss(actual, group["q95"].astype(float), 0.95),
                "q90_coverage": float((actual <= group["q90"].astype(float)).mean()),
                "q95_coverage": float((actual <= group["q95"].astype(float)).mean()),
                "bias": float((group["q50"].astype(float) - actual).mean()),
            }
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute forecast reliability metrics from forecast and actual CSVs.")
    parser.add_argument("--forecasts", type=Path, required=True)
    parser.add_argument("--actuals", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metrics = compute_forecast_metrics(pd.read_csv(args.forecasts), pd.read_csv(args.actuals))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.output, index=False)
    print(f"Wrote {len(metrics):,} metric rows to {args.output}")


if __name__ == "__main__":
    main()
