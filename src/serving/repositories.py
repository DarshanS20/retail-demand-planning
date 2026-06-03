from __future__ import annotations

from typing import Any

import pandas as pd

from src.storage.db import PROJECT_ROOT, fetch_dataframe


CALENDAR_PATH = PROJECT_ROOT / "m5-forecasting-accuracy" / "calendar.csv"
STATE_PREFIXES = {"CA", "TX", "WI"}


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


def get_category_demand_coverage(run_id: str | None = None, store_id: str | None = None) -> pd.DataFrame:
    """Per-category demand-coverage unit figures: expected (q50), 90% ceiling, 95% stress.

    These are demand-side coverage numbers, not purchase quantities.
    """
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
            {store_select},
            cat_id,
            COUNT(*) AS n_item_store_rows,
            SUM(q50) AS expected_units_h4,
            SUM(upper_90_cqr_h4) AS conservative_90_units_h4,
            SUM(upper_95_cqr_h4) AS stress_95_units_h4,
            SUM(calibrated_90_upside_unit_exposure_h4) AS upside_90_buffer_units_h4,
            SUM(calibrated_95_upside_unit_exposure_h4) AS upside_95_buffer_units_h4
        FROM forecast_item_store
        WHERE run_id = %s {store_filter}
        GROUP BY cat_id{store_group}
        ORDER BY expected_units_h4 DESC NULLS LAST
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


def get_historical_demand_context(
    run_id: str | None = None,
    forecast_origin_week: int | None = None,
    horizon_weeks: int | None = None,
    store_id: str | None = None,
    item_id: str | None = None,
    limit: int = 12,
) -> dict[str, Any]:
    window = get_run_window(run_id, forecast_origin_week, horizon_weeks)
    history = _historical_actuals(
        window["run_id"],
        window["forecast_origin_week"],
        window["horizon_weeks"],
        store_id=store_id,
        item_id=item_id,
        limit=limit,
    )
    records = history.where(pd.notna(history), None).to_dict(orient="records")
    return {
        **window,
        "history_available": bool(records),
        "history_scope": _history_scope(store_id, item_id),
        "summary": _history_summary(history),
        "records": records,
        "notes": [
            "History is based on prior forecast-origin actuals joined to expected demand where available.",
            "Actuals summarize the same horizon length as the active forecast window.",
        ],
    }


def get_run_window(
    run_id: str | None = None,
    forecast_origin_week: int | None = None,
    horizon_weeks: int | None = None,
) -> dict[str, Any]:
    if forecast_origin_week is not None:
        return {
            "run_id": str(run_id or "latest"),
            "forecast_origin_week": int(forecast_origin_week),
            "horizon_weeks": int(horizon_weeks or 4),
        }
    resolved = resolve_run_id(run_id)
    runs = fetch_dataframe(
        """
        SELECT run_id, forecast_origin_week, horizon
        FROM forecast_runs
        WHERE run_id = %s
        ORDER BY created_at DESC
        LIMIT 1
        """,
        (resolved,),
    )
    if runs.empty:
        raise LookupError(f"No forecast run metadata found for {resolved}.")
    row = runs.iloc[0]
    return {
        "run_id": resolved,
        "forecast_origin_week": int(row["forecast_origin_week"]),
        "horizon_weeks": int(horizon_weeks or row.get("horizon") or 4),
    }


def get_calendar_event_context(
    run_id: str | None = None,
    forecast_origin_week: int | None = None,
    horizon_weeks: int | None = None,
    store_id: str | None = None,
) -> dict[str, Any]:
    window = get_run_window(run_id, forecast_origin_week, horizon_weeks)
    if not CALENDAR_PATH.exists():
        return {
            **window,
            "calendar_available": False,
            "events": [],
            "snap_summary": {},
            "notes": ["M5 calendar.csv is not available in this workspace."],
        }
    calendar = pd.read_csv(CALENDAR_PATH, parse_dates=["date"])
    return build_calendar_event_context(calendar, store_id=store_id, **window)


def build_calendar_event_context(
    calendar: pd.DataFrame,
    *,
    run_id: str,
    forecast_origin_week: int,
    horizon_weeks: int,
    store_id: str | None = None,
) -> dict[str, Any]:
    required = {"date", "wm_yr_wk"}
    missing = sorted(required - set(calendar.columns))
    if missing:
        return {
            "run_id": run_id,
            "forecast_origin_week": forecast_origin_week,
            "horizon_weeks": horizon_weeks,
            "calendar_available": False,
            "events": [],
            "snap_summary": {},
            "notes": [f"Calendar is missing required columns: {missing}."],
        }

    calendar = calendar.copy()
    calendar["date"] = pd.to_datetime(calendar["date"])
    week_order = (
        calendar.groupby("wm_yr_wk")["date"]
        .agg(["min", "max"])
        .reset_index()
        .sort_values("min")
        .reset_index(drop=True)
    )
    positions = {int(row.wm_yr_wk): idx for idx, row in week_order.iterrows()}
    origin_pos = positions.get(int(forecast_origin_week))
    if origin_pos is None:
        return {
            "run_id": run_id,
            "forecast_origin_week": forecast_origin_week,
            "horizon_weeks": horizon_weeks,
            "calendar_available": True,
            "events": [],
            "snap_summary": {},
            "notes": ["Forecast origin week is not present in the M5 calendar."],
        }

    target_weeks = [
        int(week_order.iloc[pos]["wm_yr_wk"])
        for pos in range(origin_pos + 1, min(origin_pos + 1 + int(horizon_weeks), len(week_order)))
    ]
    origin_week = week_order.iloc[origin_pos]
    target_rows = calendar[calendar["wm_yr_wk"].isin(target_weeks)]
    origin_rows = calendar[calendar["wm_yr_wk"] == int(forecast_origin_week)]
    state = _state_from_store(store_id)
    return {
        "run_id": run_id,
        "forecast_origin_week": int(forecast_origin_week),
        "horizon_weeks": int(horizon_weeks),
        "calendar_available": True,
        "forecast_origin_window": _date_window(origin_week["min"], origin_week["max"]),
        "target_period": _date_window(target_rows["date"].min(), target_rows["date"].max()) if not target_rows.empty else {},
        "target_weeks": target_weeks,
        "events": _event_records(target_rows),
        "origin_week_events": _event_records(origin_rows),
        "snap_summary": _snap_summary(target_rows, state),
        "notes": _calendar_notes(state, len(target_weeks), int(horizon_weeks)),
    }


def _date_window(start: object, end: object) -> dict[str, str]:
    return {
        "start": pd.to_datetime(start).date().isoformat(),
        "end": pd.to_datetime(end).date().isoformat(),
    }


def _state_from_store(store_id: str | None) -> str | None:
    if not store_id:
        return None
    state = str(store_id).split("_", 1)[0].upper()
    return state if state in STATE_PREFIXES else None


def _event_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in frame.sort_values("date").itertuples(index=False):
        for suffix in ["1", "2"]:
            name = getattr(row, f"event_name_{suffix}", None)
            if pd.isna(name):
                continue
            event_type = getattr(row, f"event_type_{suffix}", None)
            records.append(
                {
                    "date": pd.to_datetime(getattr(row, "date")).date().isoformat(),
                    "week": int(getattr(row, "wm_yr_wk")),
                    "event_name": str(name),
                    "event_type": None if pd.isna(event_type) else str(event_type),
                }
            )
    return records


def _snap_summary(frame: pd.DataFrame, state: str | None) -> dict[str, Any]:
    states = [state] if state else sorted(STATE_PREFIXES)
    summary: dict[str, Any] = {}
    for state_code in states:
        column = f"snap_{state_code}"
        if column not in frame:
            continue
        snap_days = frame[pd.to_numeric(frame[column], errors="coerce").fillna(0).astype(int) == 1]
        summary[state_code] = {
            "snap_days_in_target_period": int(len(snap_days)),
            "snap_dates": [pd.to_datetime(value).date().isoformat() for value in snap_days["date"].head(10)],
        }
    return summary


def _calendar_notes(state: str | None, available_weeks: int, requested_weeks: int) -> list[str]:
    notes = [
        "Events and SNAP flags come from the M5 calendar artifact and can explain timing context, not causal lift by themselves.",
    ]
    if state:
        notes.append(f"SNAP summary is restricted to {state}, inferred from the active store id.")
    else:
        notes.append("No active store state is selected, so SNAP is summarized separately for CA, TX, and WI.")
    if available_weeks < requested_weeks:
        notes.append("The calendar ended before the full requested forecast horizon was available.")
    return notes


def _historical_actuals(
    run_id: str,
    forecast_origin_week: int,
    horizon_weeks: int,
    *,
    store_id: str | None,
    item_id: str | None,
    limit: int,
) -> pd.DataFrame:
    params: list[Any] = [run_id, int(horizon_weeks), int(forecast_origin_week)]
    filters = ["f.run_id = %s", "a.horizon_weeks = %s", "a.forecast_origin_week < %s"]
    if store_id:
        filters.append("a.store_id = %s")
        params.append(store_id)
    if item_id:
        filters.append("a.item_id = %s")
        params.append(item_id)
    params.append(int(limit))
    where_clause = " AND ".join(filters)
    return fetch_dataframe(
        f"""
        SELECT
            a.forecast_origin_week,
            a.horizon_weeks,
            COUNT(*) AS n_item_store_rows,
            SUM(a.actual_cumulative_demand) AS actual_units,
            SUM(f.q50) AS expected_units,
            SUM(a.actual_cumulative_demand - f.q50) AS demand_gap_units,
            AVG(a.actual_cumulative_demand - f.q50) AS avg_item_gap_units,
            SUM(a.actual_value) AS actual_value,
            SUM(f.q50_value) AS expected_value,
            SUM(a.actual_value - f.q50_value) AS demand_gap_value
        FROM actuals a
        JOIN forecasts f
          ON f.forecast_origin_week = a.forecast_origin_week
         AND f.store_id = a.store_id
         AND f.item_id = a.item_id
         AND f.horizon_weeks = a.horizon_weeks
        WHERE {where_clause}
        GROUP BY a.forecast_origin_week, a.horizon_weeks
        ORDER BY a.forecast_origin_week DESC
        LIMIT %s
        """,
        tuple(params),
    )


def _history_scope(store_id: str | None, item_id: str | None) -> str:
    if store_id and item_id:
        return "item_store"
    if store_id:
        return "store"
    return "portfolio"


def _history_summary(history: pd.DataFrame) -> dict[str, Any]:
    if history.empty:
        return {
            "n_periods": 0,
            "direction": "no_history",
            "notes": ["No prior actuals were found for this active scope and horizon."],
        }
    ordered = history.sort_values("forecast_origin_week")
    gaps = pd.to_numeric(ordered["demand_gap_units"], errors="coerce").dropna()
    actuals = pd.to_numeric(ordered["actual_units"], errors="coerce").dropna()
    expected = pd.to_numeric(ordered["expected_units"], errors="coerce").dropna()
    recent = ordered.iloc[-1]
    avg_gap = float(gaps.mean()) if not gaps.empty else None
    direction = "close_to_expected"
    if avg_gap is not None and not expected.empty:
        baseline = max(abs(float(expected.mean())), 1.0)
        relative_gap = avg_gap / baseline
        if relative_gap > 0.05:
            direction = "running_above_expected"
        elif relative_gap < -0.05:
            direction = "running_below_expected"
    return {
        "n_periods": int(len(ordered)),
        "direction": direction,
        "avg_actual_units": round(float(actuals.mean()), 4) if not actuals.empty else None,
        "avg_expected_units": round(float(expected.mean()), 4) if not expected.empty else None,
        "avg_demand_gap_units": round(avg_gap, 4) if avg_gap is not None else None,
        "latest_forecast_origin_week": int(recent["forecast_origin_week"]),
        "latest_actual_units": _none_if_na(recent.get("actual_units")),
        "latest_expected_units": _none_if_na(recent.get("expected_units")),
        "latest_demand_gap_units": _none_if_na(recent.get("demand_gap_units")),
    }


def _none_if_na(value: Any) -> Any:
    return None if pd.isna(value) else value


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
