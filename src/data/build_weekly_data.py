from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def build_weekly_item_store_demand(raw_dir: Path, output_path: Path) -> pd.DataFrame:
    """Aggregate M5 daily sales columns into weekly item-store demand.

    This function is intentionally lightweight for V1. It documents and supports
    the future production input/output shape without being required by the dummy
    dashboard.
    """
    sales_path = raw_dir / "sales_train_evaluation.csv"
    calendar_path = raw_dir / "calendar.csv"
    if not sales_path.exists() or not calendar_path.exists():
        raise FileNotFoundError("Expected sales_train_evaluation.csv and calendar.csv in the raw M5 directory.")

    sales = pd.read_csv(sales_path)
    calendar = pd.read_csv(calendar_path, usecols=["d", "wm_yr_wk"])
    day_to_week = calendar.set_index("d")["wm_yr_wk"].to_dict()
    day_columns = [column for column in sales.columns if column.startswith("d_")]
    weeks = sorted({day_to_week[column] for column in day_columns if column in day_to_week})

    weekly = sales[["store_id", "item_id", "dept_id", "cat_id", "state_id"]].copy()
    for week in weeks:
        days = [day for day in day_columns if day_to_week.get(day) == week]
        weekly[str(week)] = sales[days].sum(axis=1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    weekly.to_csv(output_path, index=False)
    return weekly


def main() -> None:
    parser = argparse.ArgumentParser(description="Build weekly item-store demand from raw M5 files.")
    parser.add_argument("--raw-dir", type=Path, default=Path("m5-forecasting-accuracy"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/weekly_item_store_demand.csv"))
    args = parser.parse_args()
    frame = build_weekly_item_store_demand(args.raw_dir, args.output)
    print(f"Wrote {len(frame):,} item-store rows to {args.output}")


if __name__ == "__main__":
    main()
