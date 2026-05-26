from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.artifacts.dashboard_adapter import assign_split, build_actuals, build_forecasts, build_weekly_value_backtest
from src.artifacts.inference import StoreModelRegistry
from src.artifacts.validation import parse_model_filename, validate_artifacts


class ArtifactValidationTests(unittest.TestCase):
    def test_parse_model_filename_with_store_id(self) -> None:
        parsed = parse_model_filename(Path("lgb_CA_1_h4_q50.txt"))
        self.assertEqual(parsed, ("CA_1", 4, "q50"))

    def test_validate_artifacts_reports_missing_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            artifact_dir = Path(tmp)
            (artifact_dir / "metadata.json").write_text(
                json.dumps(
                    {
                        "stores": ["CA_1"],
                        "horizons": [4],
                        "quantile_labels": ["q50"],
                        "model_count": 1,
                    }
                )
            )
            pd.DataFrame(
                [
                    {
                        "store_id": "CA_1",
                        "item_id": "FOODS_1_001",
                        "cat_id": "FOODS",
                        "dept_id": "FOODS_1",
                        "state_id": "CA",
                        "wm_yr_wk": 11526,
                        "horizon": 4,
                        "target": 10,
                        "final_q50": 9,
                        "final_q90": 12,
                        "final_q95": 14,
                        "segment": "medium",
                        "zero_share_segment": "low_zero_share",
                    }
                ]
            ).to_csv(artifact_dir / "final_test_predictions.csv", index=False)
            pd.DataFrame(
                [
                    {
                        "store_id": "CA_1",
                        "horizon": 4,
                        "q90_coverage": 1.0,
                        "q95_coverage": 1.0,
                        "pb_q50": 0.5,
                        "pb_q90": 0.2,
                        "pb_q95": 0.1,
                        "bias": -1.0,
                        "n_rows": 1,
                    }
                ]
            ).to_csv(artifact_dir / "store_level_summary.csv", index=False)

            with self.assertRaisesRegex(ValueError, "Missing model files"):
                validate_artifacts(artifact_dir)


class DashboardAdapterTests(unittest.TestCase):
    def test_build_dashboard_tables_use_expected_contract(self) -> None:
        predictions = pd.DataFrame(
            [
                {
                    "store_id": "CA_1",
                    "item_id": "FOODS_1_001",
                    "cat_id": "FOODS",
                    "dept_id": "FOODS_1",
                    "state_id": "CA",
                    "wm_yr_wk": 11539,
                    "horizon": 4,
                    "target": 10,
                    "final_q50": 9,
                    "final_q90": 12,
                    "final_q95": 14,
                    "segment": "medium",
                    "zero_share_segment": "low_zero_share",
                }
            ]
        )

        forecasts = build_forecasts(predictions)
        actuals = build_actuals(predictions)

        self.assertIn("forecast_origin_week", forecasts.columns)
        self.assertIn("horizon_weeks", forecasts.columns)
        self.assertIn("split", forecasts.columns)
        self.assertIn("q50", forecasts.columns)
        self.assertIn("value_exposure", forecasts.columns)
        self.assertEqual(forecasts.loc[0, "demand_segment"], "medium")
        self.assertEqual(forecasts.loc[0, "split"], "test")
        self.assertEqual(actuals.loc[0, "split"], "test")
        self.assertEqual(actuals.loc[0, "actual_cumulative_demand"], 10)

    def test_assign_split_uses_documented_origin_windows(self) -> None:
        self.assertEqual(assign_split(11101), "train")
        self.assertEqual(assign_split(11438), "train")
        self.assertEqual(assign_split(11447), "calibration")
        self.assertEqual(assign_split(11525), "calibration")
        self.assertEqual(assign_split(11534), "calibration")
        self.assertEqual(assign_split(11539), "test")
        self.assertEqual(assign_split(11608), "test")
        self.assertEqual(assign_split(11612), "gap_or_unused")
        self.assertEqual(assign_split(11439), "calibration")

    def test_build_dashboard_forecasts_adds_value_fields_from_origin_price(self) -> None:
        predictions = pd.DataFrame(
            [
                {
                    "store_id": "CA_1",
                    "item_id": "FOODS_1_001",
                    "cat_id": "FOODS",
                    "dept_id": "FOODS_1",
                    "state_id": "CA",
                    "wm_yr_wk": 11526,
                    "horizon": 4,
                    "target": 10,
                    "final_q50": 9,
                    "final_q90": 12,
                    "final_q95": 14,
                    "segment": "medium",
                    "zero_share_segment": "low_zero_share",
                }
            ]
        )
        prices = pd.DataFrame(
            [
                {
                    "store_id": "CA_1",
                    "item_id": "FOODS_1_001",
                    "forecast_origin_week": 11526,
                    "sell_price": 2.5,
                }
            ]
        )

        forecasts = build_forecasts(predictions, prices)
        actuals = build_actuals(predictions, prices)

        self.assertEqual(forecasts.loc[0, "sell_price"], 2.5)
        self.assertEqual(forecasts.loc[0, "q50_value"], 22.5)
        self.assertEqual(forecasts.loc[0, "q90_value"], 30.0)
        self.assertEqual(forecasts.loc[0, "value_exposure"], 7.5)
        self.assertEqual(forecasts.loc[0, "q95_stress_value_exposure"], 5.0)
        self.assertIn("review_reason", forecasts.columns)
        self.assertEqual(actuals.loc[0, "actual_value"], 25.0)

    def test_review_needed_is_top_decile_by_value_exposure_per_window(self) -> None:
        predictions = pd.DataFrame(
            [
                {
                    "store_id": "CA_1",
                    "item_id": f"ITEM_{idx:03d}",
                    "cat_id": "FOODS",
                    "dept_id": "FOODS_1",
                    "state_id": "CA",
                    "wm_yr_wk": 11526,
                    "horizon": 4,
                    "target": idx,
                    "final_q50": 10,
                    "final_q90": 10 + idx,
                    "final_q95": 12 + idx,
                    "segment": "medium",
                    "zero_share_segment": "low_zero",
                }
                for idx in range(1, 21)
            ]
        )
        prices = pd.DataFrame(
            [
                {
                    "store_id": "CA_1",
                    "item_id": f"ITEM_{idx:03d}",
                    "forecast_origin_week": 11526,
                    "sell_price": 1.0,
                }
                for idx in range(1, 21)
            ]
        )

        forecasts = build_forecasts(predictions, prices)

        self.assertEqual(int(forecasts["review_needed"].sum()), 2)
        self.assertTrue(forecasts.sort_values("value_exposure").tail(2)["review_needed"].all())

    def test_weekly_value_backtest_aggregates_value_at_stake(self) -> None:
        forecasts = pd.DataFrame(
            [
                {
                    "forecast_origin_week": 11526,
                    "store_id": "CA_1",
                    "item_id": "FOODS_1_001",
                    "horizon_weeks": 4,
                    "q50": 9,
                    "q90": 12,
                    "q95": 14,
                    "q50_value": 22.5,
                    "q90_value": 30.0,
                    "q95_value": 35.0,
                    "unit_uncertainty": 3,
                    "q95_stress_unit_exposure": 2,
                    "value_exposure": 7.5,
                    "q95_stress_value_exposure": 5.0,
                }
            ]
        )
        actuals = pd.DataFrame(
            [
                {
                    "forecast_origin_week": 11526,
                    "store_id": "CA_1",
                    "item_id": "FOODS_1_001",
                    "horizon_weeks": 4,
                    "actual_cumulative_demand": 10,
                    "actual_value": 25.0,
                }
            ]
        )

        weekly = build_weekly_value_backtest(forecasts, actuals)

        self.assertEqual(weekly.loc[0, "baseline_expected_value"], 22.5)
        self.assertEqual(weekly.loc[0, "actual_realized_value"], 25.0)
        self.assertEqual(weekly.loc[0, "total_q90_value_at_stake"], 30.0)
        self.assertEqual(weekly.loc[0, "q90_upside_value_exposure"], 7.5)
        self.assertTrue(bool(weekly.loc[0, "covered_by_q90"]))


class InferenceTests(unittest.TestCase):
    def test_store_prediction_rejects_mixed_store_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            artifact_dir = Path(tmp)
            (artifact_dir / "metadata.json").write_text(
                json.dumps(
                    {
                        "feature_cols": ["item_id"],
                        "categorical_cols": ["item_id"],
                        "quantile_labels": ["q50", "q90", "q95"],
                    }
                )
            )
            registry = StoreModelRegistry(artifact_dir)
            rows = pd.DataFrame({"store_id": ["CA_1", "CA_2"], "item_id": ["a", "b"]})

            with self.assertRaisesRegex(ValueError, "can only score rows for that store"):
                registry.predict_store(rows, "CA_1", 4)


if __name__ == "__main__":
    unittest.main()
