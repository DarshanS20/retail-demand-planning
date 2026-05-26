from __future__ import annotations

from pathlib import Path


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
