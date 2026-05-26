from __future__ import annotations

from typing import Any

import pandas as pd

from src.storage.db import fetch_dataframe


def latest_run_id() -> str:
    runs = fetch_dataframe("SELECT run_id FROM forecast_runs ORDER BY created_at DESC LIMIT 1")
    if runs.empty:
        raise LookupError("No forecast runs are loaded.")
    return str(runs.iloc[0]["run_id"])


def resolve_run_id(run_id: str | None = None) -> str:
    if run_id in {None, "", "latest"}:
        return latest_run_id()
    return str(run_id)


def table_records(table: str) -> list[dict[str, Any]]:
    allowed = {
        "forecast_runs",
        "forecasts",
        "actuals",
        "forecast_metrics",
        "historical_weekly_demand",
        "weekly_value_backtest",
    }
    if table == "historical_weekly_demand":
        return []
    if table == "weekly_value_backtest":
        return []
    if table not in allowed:
        raise ValueError(f"Unsupported dashboard table: {table}")
    frame = fetch_dataframe(f"SELECT * FROM {table}")
    return frame.to_dict(orient="records")


def get_runs() -> pd.DataFrame:
    return fetch_dataframe("SELECT * FROM forecast_runs ORDER BY created_at DESC")


def get_forecast_snapshot(run_id: str | None = None, limit: int = 500) -> pd.DataFrame:
    resolved = resolve_run_id(run_id)
    return fetch_dataframe(
        """
        SELECT *
        FROM forecast_item_store
        WHERE run_id = %s
        ORDER BY calibrated_90_upside_value_exposure_h4 DESC NULLS LAST
        LIMIT %s
        """,
        (resolved, int(limit)),
    )


def get_portfolio_snapshot(run_id: str | None = None) -> pd.DataFrame:
    resolved = resolve_run_id(run_id)
    return fetch_dataframe(
        """
        SELECT
            run_id,
            forecast_origin_week,
            horizon,
            COUNT(*) AS n_item_store_rows,
            SUM(q50_value_h4) AS sum_q50_value_h4,
            SUM(upper_90_cqr_value_h4) AS sum_upper_90_cqr_value_h4,
            SUM(upper_95_cqr_value_h4) AS sum_upper_95_cqr_value_h4,
            SUM(calibrated_90_upside_value_exposure_h4) AS sum_calibrated_90_upside_value_exposure_h4,
            SUM(calibrated_95_upside_value_exposure_h4) AS sum_calibrated_95_upside_value_exposure_h4
        FROM forecast_item_store
        WHERE run_id = %s
        GROUP BY run_id, forecast_origin_week, horizon
        ORDER BY forecast_origin_week DESC
        LIMIT 25
        """,
        (resolved,),
    )


def get_item_store(run_id: str | None, store_id: str, item_id: str) -> pd.DataFrame:
    resolved = resolve_run_id(run_id)
    return fetch_dataframe(
        """
        SELECT *
        FROM forecast_item_store
        WHERE run_id = %s AND store_id = %s AND item_id = %s
        ORDER BY forecast_origin_week DESC
        """,
        (resolved, store_id, item_id),
    )


def get_review_queue(run_id: str | None = None, store_id: str | None = None, top_k: int = 100) -> pd.DataFrame:
    resolved = resolve_run_id(run_id)
    params: list[Any] = [resolved]
    store_filter = ""
    if store_id:
        store_filter = "AND store_id = %s"
        params.append(store_id)
    params.append(int(top_k))
    return fetch_dataframe(
        f"""
        SELECT *
        FROM forecast_risk_scores
        WHERE run_id = %s {store_filter}
        ORDER BY priority_score DESC
        LIMIT %s
        """,
        tuple(params),
    )


def get_store_summary(run_id: str | None = None, store_id: str | None = None) -> pd.DataFrame:
    resolved = resolve_run_id(run_id)
    params: list[Any] = [resolved]
    store_filter = ""
    if store_id:
        store_filter = "AND store_id = %s"
        params.append(store_id)
    return fetch_dataframe(
        f"""
        SELECT *
        FROM store_risk_summary
        WHERE run_id = %s {store_filter}
        ORDER BY sum_calibrated_90_upside_value_exposure_h4 DESC NULLS LAST
        """,
        tuple(params),
    )


def get_category_summary(run_id: str | None = None, store_id: str | None = None) -> pd.DataFrame:
    resolved = resolve_run_id(run_id)
    params: list[Any] = [resolved]
    store_filter = ""
    if store_id:
        store_filter = "AND store_id = %s"
        params.append(store_id)
    return fetch_dataframe(
        f"""
        SELECT *
        FROM category_risk_summary
        WHERE run_id = %s {store_filter}
        ORDER BY sum_calibrated_90_upside_value_exposure_h4 DESC NULLS LAST
        """,
        tuple(params),
    )


def get_revenue_exposure_category_inputs(run_id: str | None = None, store_id: str | None = None) -> pd.DataFrame:
    resolved = resolve_run_id(run_id)
    params: list[Any] = [resolved]
    store_filter = ""
    store_select = "store_id"
    store_group = ", store_id"
    if store_id:
        store_filter = "AND store_id = %s"
        params.append(store_id)
    else:
        store_select = "NULL::TEXT AS store_id"
        store_group = ""
    return fetch_dataframe(
        f"""
        SELECT
            run_id,
            forecast_origin_week,
            horizon,
            {store_select},
            cat_id AS category,
            cat_id,
            COUNT(*) AS n_item_store_rows,
            SUM(q50_value_h4) AS q50_value_h4,
            SUM(upper_90_cqr_value_h4) AS upper_90_cqr_value_h4,
            SUM(upper_95_cqr_value_h4) AS upper_95_cqr_value_h4,
            SUM(calibrated_90_upside_value_exposure_h4) AS q90_upside_value_exposure_h4,
            SUM(calibrated_95_upside_value_exposure_h4) AS q95_stress_value_exposure_h4,
            SUM(CASE WHEN review_needed THEN 1 ELSE 0 END) AS review_flagged_rows,
            SUM(CASE WHEN LOWER(COALESCE(demand_segment, '')) LIKE '%%intermittent%%' THEN 1 ELSE 0 END) AS intermittent_rows,
            SUM(CASE WHEN LOWER(COALESCE(zero_share_segment, '')) LIKE '%%high_zero%%' THEN 1 ELSE 0 END) AS high_zero_rows,
            SUM(upper_90_cqr_h4 - lower_90_cqr_h4) AS interval_width_h4,
            ARRAY_AGG(DISTINCT dept_id) FILTER (WHERE dept_id IS NOT NULL) AS top_departments
        FROM forecast_item_store
        WHERE run_id = %s {store_filter}
        GROUP BY run_id, forecast_origin_week, horizon{store_group}, cat_id
        ORDER BY q90_upside_value_exposure_h4 DESC NULLS LAST
        """,
        tuple(params),
    )


def get_calibration_summary(run_id: str | None = None, store_id: str | None = None) -> pd.DataFrame:
    resolved = resolve_run_id(run_id)
    params: list[Any] = [resolved]
    store_filter = ""
    if store_id:
        store_filter = "AND store_id = %s"
        params.append(store_id)
    return fetch_dataframe(
        f"""
        SELECT *
        FROM calibration_summary
        WHERE run_id = %s {store_filter}
        ORDER BY store_id, interval_level
        """,
        tuple(params),
    )


def get_model_registry(run_id: str | None = None) -> pd.DataFrame:
    _ = run_id
    return fetch_dataframe("SELECT * FROM model_registry ORDER BY store_id, horizon, quantile")


def get_llm_audit_events(limit: int = 25) -> pd.DataFrame:
    return fetch_dataframe(
        """
        SELECT
            event_id,
            session_id,
            run_id,
            page,
            scope_json,
            question,
            answer,
            tools_used,
            guardrail_status,
            guardrail_notes,
            langsmith_trace_url,
            model_name,
            created_at
        FROM llm_audit_log
        ORDER BY created_at DESC
        LIMIT %s
        """,
        (int(limit),),
    )


def get_llm_tool_calls(session_id: str | None = None, limit: int = 25) -> pd.DataFrame:
    params: list[Any] = []
    session_filter = ""
    if session_id:
        session_filter = "WHERE session_id = %s"
        params.append(session_id)
    params.append(int(limit))
    return fetch_dataframe(
        f"""
        SELECT
            tool_call_id,
            session_id,
            tool_name,
            tool_args,
            scope_json,
            result_summary,
            langsmith_trace_url,
            created_at
        FROM llm_tool_calls
        {session_filter}
        ORDER BY created_at DESC
        LIMIT %s
        """,
        tuple(params),
    )
