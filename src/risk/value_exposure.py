from __future__ import annotations

import pandas as pd


def add_calibrated_value_exposure(frame: pd.DataFrame) -> pd.DataFrame:
    """Add planner-facing exposure fields from calibrated CQR upper bounds.

    Raw quantiles remain useful for lineage and diagnostics, but dashboard and
    analyst-facing exposure should be based on calibrated interval bounds.
    """

    data = frame.copy()
    for column in ["q50", "sell_price", "upper_90_cqr", "upper_95_cqr", "q90", "q95"]:
        if column in data:
            data[column] = pd.to_numeric(data[column], errors="coerce")

    price = data["sell_price"] if "sell_price" in data else pd.NA
    q50 = data["q50"]
    upper_90 = data["upper_90_cqr"] if "upper_90_cqr" in data else data.get("q90", q50)
    upper_95 = data["upper_95_cqr"] if "upper_95_cqr" in data else data.get("q95", q50)

    data["q50_value"] = q50 * price
    data["upper_90_cqr_value"] = upper_90 * price
    data["upper_95_cqr_value"] = upper_95 * price
    data["calibrated_90_upside_unit_exposure"] = (upper_90 - q50).clip(lower=0)
    data["calibrated_95_upside_unit_exposure"] = (upper_95 - q50).clip(lower=0)
    data["calibrated_90_upside_value_exposure"] = data["calibrated_90_upside_unit_exposure"] * price
    data["calibrated_95_upside_value_exposure"] = data["calibrated_95_upside_unit_exposure"] * price
    data["value_exposure"] = data["calibrated_90_upside_value_exposure"]
    return data
