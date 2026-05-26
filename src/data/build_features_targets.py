from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


HORIZONS = [4, 8]
LAGS = [1, 2, 3, 4, 8, 13, 26, 52]


def build_origin_week_features_targets(weekly_path: Path, output_path: Path) -> pd.DataFrame:
    """Create origin-week rows with cumulative future targets for h=4 and h=8.

    Each target is the total demand from weeks t+1 through t+h. The output is a
    schema-compatible training table for later real model work.
    """
    weekly = pd.read_csv(weekly_path)
    id_columns = ["store_id", "item_id", "dept_id", "cat_id", "state_id"]
    week_columns = [column for column in weekly.columns if column not in id_columns]
    week_columns = sorted(week_columns, key=lambda value: int(value))

    long = weekly.melt(id_vars=id_columns, value_vars=week_columns, var_name="forecast_origin_week", value_name="units")
    long["forecast_origin_week"] = long["forecast_origin_week"].astype(int)
    long = long.sort_values(["store_id", "item_id", "forecast_origin_week"])
    group = long.groupby(["store_id", "item_id"])["units"]

    for lag in LAGS:
        long[f"lag_{lag}w"] = group.shift(lag)
    long["rolling_4w_mean"] = group.transform(lambda values: values.shift(1).rolling(4).mean())
    long["rolling_8w_mean"] = group.transform(lambda values: values.shift(1).rolling(8).mean())
    long["rolling_4w_zero_share"] = group.transform(
        lambda values: values.shift(1).rolling(4).apply(lambda window: (window == 0).mean(), raw=True)
    )

    rows = []
    for horizon in HORIZONS:
        target = group.transform(lambda values, h=horizon: values.shift(-1).rolling(h).sum().shift(-(h - 1)))
        horizon_frame = long.copy()
        horizon_frame["horizon_weeks"] = horizon
        horizon_frame["target_cumulative_demand"] = target
        rows.append(horizon_frame)

    features = pd.concat(rows, ignore_index=True).dropna(subset=["target_cumulative_demand"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_path, index=False)
    return features


def main() -> None:
    parser = argparse.ArgumentParser(description="Build feature and cumulative target table.")
    parser.add_argument("--weekly", type=Path, default=Path("data/processed/weekly_item_store_demand.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/features_targets.csv"))
    args = parser.parse_args()
    frame = build_origin_week_features_targets(args.weekly, args.output)
    print(f"Wrote {len(frame):,} origin-horizon rows to {args.output}")


if __name__ == "__main__":
    main()
