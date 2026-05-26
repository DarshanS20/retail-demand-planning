from __future__ import annotations

import pandas as pd


def test_dashboard_value_exposure_uses_calibrated_upper_bounds() -> None:
    forecasts = pd.read_csv("artifacts/m5_demand_planning/dashboard/forecasts.csv")
    required = {
        "q50",
        "sell_price",
        "upper_90_cqr",
        "upper_95_cqr",
        "upper_90_cqr_value",
        "upper_95_cqr_value",
        "calibrated_90_upside_value_exposure",
        "calibrated_95_upside_value_exposure",
        "value_exposure",
    }
    assert required.issubset(forecasts.columns)

    priced = forecasts.dropna(subset=["sell_price", "upper_90_cqr", "upper_95_cqr", "q50"])
    assert ((priced["upper_90_cqr"] * priced["sell_price"]) - priced["upper_90_cqr_value"]).abs().max() < 1e-6
    assert ((priced["upper_95_cqr"] * priced["sell_price"]) - priced["upper_95_cqr_value"]).abs().max() < 1e-6

    expected_90 = (priced["upper_90_cqr"] - priced["q50"]).clip(lower=0) * priced["sell_price"]
    expected_95 = (priced["upper_95_cqr"] - priced["q50"]).clip(lower=0) * priced["sell_price"]
    assert (expected_90 - priced["calibrated_90_upside_value_exposure"]).abs().max() < 1e-6
    assert (expected_95 - priced["calibrated_95_upside_value_exposure"]).abs().max() < 1e-6
    assert (priced["value_exposure"] - priced["calibrated_90_upside_value_exposure"]).abs().max() < 1e-6
