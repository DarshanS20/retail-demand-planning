from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.serving.repositories import build_calendar_event_context


def test_serving_schema_contains_model_lifecycle_tables() -> None:
    schema = Path("src/storage/create_tables.sql").read_text()
    for table in [
        "model_registry",
        "forecast_item_store",
        "cqr_corrections",
        "calibration_summary",
        "llm_audit_log",
        "llm_tool_calls",
    ]:
        assert f"CREATE TABLE {table}" in schema
    assert "mlflow_run_id" in schema
    assert "calibrated_90_upside_value_exposure_h4" in schema


def test_calendar_event_context_summarizes_events_and_state_snap() -> None:
    calendar = pd.DataFrame(
        [
            {"date": "2015-11-21", "wm_yr_wk": 11543, "event_name_1": None, "event_type_1": None, "event_name_2": None, "event_type_2": None, "snap_CA": 0, "snap_TX": 0, "snap_WI": 0},
            {"date": "2015-11-28", "wm_yr_wk": 11544, "event_name_1": "Thanksgiving", "event_type_1": "National", "event_name_2": None, "event_type_2": None, "snap_CA": 1, "snap_TX": 0, "snap_WI": 0},
            {"date": "2015-12-05", "wm_yr_wk": 11545, "event_name_1": None, "event_type_1": None, "event_name_2": "Chanukah End", "event_type_2": "Religious", "snap_CA": 1, "snap_TX": 1, "snap_WI": 0},
        ]
    )

    context = build_calendar_event_context(
        calendar,
        run_id="run_1",
        forecast_origin_week=11543,
        horizon_weeks=2,
        store_id="CA_1",
    )

    assert context["target_weeks"] == [11544, 11545]
    assert [event["event_name"] for event in context["events"]] == ["Thanksgiving", "Chanukah End"]
    assert context["snap_summary"]["CA"]["snap_days_in_target_period"] == 2
