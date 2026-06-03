from __future__ import annotations

from inspect import signature
from typing import Any, Callable

import pandas as pd

from src.llm.scope import ContextScope
from src.llm.strategy import build_revenue_exposure_playbook
from src.serving import repositories as repo


METRIC_DEFINITIONS = {
    # Point forecast
    "q50": "Central cumulative 4-week unit demand forecast (median). CQR does not calibrate this value.",
    # Raw LightGBM quantiles — pre-calibration
    "raw_q05": "Raw LightGBM 5th-percentile output before CQR calibration. Used as the lower anchor for 90% CQR scoring.",
    "raw_q50": "Raw LightGBM median output before CQR calibration.",
    "raw_q90": "Raw LightGBM 90th-percentile output before CQR calibration.",
    "raw_q95": "Raw LightGBM 95th-percentile output before CQR calibration. Used as the upper anchor for 90% CQR scoring.",
    "raw_q025": "Raw LightGBM 2.5th-percentile output before CQR calibration. Lower anchor for 95% CQR scoring.",
    "raw_q975": "Raw LightGBM 97.5th-percentile output before CQR calibration. Upper anchor for 95% CQR scoring.",
    # CQR correction factors
    "cqr_qhat": "Store-level 90% CQR correction factor. Added/subtracted from the raw interval to achieve empirical 90% coverage.",
    "cqr95_qhat": "Store-level 95% CQR correction factor. Added/subtracted from the raw interval to achieve empirical 95% coverage.",
    # Calibrated 90% interval bounds
    "lower_90_cqr": "Calibrated 90% lower bound: raw_q05 minus the store-level cqr_qhat. Planner-facing downside scenario.",
    "upper_90_cqr": "Calibrated 90% upper bound: raw_q95 plus the store-level cqr_qhat. Primary planner-facing upside bound.",
    "lower_90_cqr_h4": "Same as lower_90_cqr, stored on the forecast_item_store table with horizon suffix.",
    "upper_90_cqr_h4": "Same as upper_90_cqr, stored on the forecast_item_store table with horizon suffix.",
    # Calibrated 95% interval bounds
    "lower_95_cqr": "Calibrated 95% lower bound: raw_q025 minus the store-level cqr95_qhat. Stress downside scenario.",
    "upper_95_cqr": "Calibrated 95% upper bound: raw_q975 plus the store-level cqr95_qhat. Stress upside scenario.",
    "lower_95_cqr_h4": "Same as lower_95_cqr, stored on the forecast_item_store table with horizon suffix.",
    "upper_95_cqr_h4": "Same as upper_95_cqr, stored on the forecast_item_store table with horizon suffix.",
    # Unit exposure (upside above median)
    "calibrated_90_upside_unit_exposure": "max(0, upper_90_cqr - q50). Units the planner may need to cover beyond the median at 90% confidence.",
    "calibrated_95_upside_unit_exposure": "max(0, upper_95_cqr - q50). Units the planner may need to cover beyond the median at 95% stress confidence.",
    "calibrated_90_upside_unit_exposure_h4": "Same as calibrated_90_upside_unit_exposure on the forecast_item_store table.",
    "calibrated_95_upside_unit_exposure_h4": "Same as calibrated_95_upside_unit_exposure on the forecast_item_store table.",
    # Value exposure (unit exposure × sell price)
    "calibrated_90_upside_value_exposure": "calibrated_90_upside_unit_exposure multiplied by the forecast-origin sell price. Dollar value at risk at 90% confidence.",
    "calibrated_95_upside_value_exposure": "calibrated_95_upside_unit_exposure multiplied by the forecast-origin sell price. Dollar value at risk at 95% stress confidence.",
    "calibrated_90_upside_value_exposure_h4": "Same as calibrated_90_upside_value_exposure on the forecast_item_store table.",
    "calibrated_95_upside_value_exposure_h4": "Same as calibrated_95_upside_value_exposure on the forecast_item_store table.",
    # Value at upper bound
    "upper_90_cqr_value": "upper_90_cqr multiplied by sell price. Total revenue exposure at the 90% calibrated upper bound.",
    "upper_95_cqr_value": "upper_95_cqr multiplied by sell price. Total revenue exposure at the 95% calibrated stress bound.",
}

TOOL_DESCRIPTIONS = {
    "get_portfolio_snapshot": "Read the current portfolio-level demand and exposure snapshot for the active forecast run.",
    "get_store_summary": "Read store-level demand, uncertainty, and exposure summary rows for the active forecast run.",
    "get_category_summary": "Read top-level category summaries for FOODS, HOUSEHOLD, and HOBBIES within the active scope.",
    "get_store_review_queue": "Read the highest-priority item/store review rows for demand planning triage.",
    "get_revenue_exposure_playbook": "Read deterministic Conservative, Growth, and Test revenue exposure scenarios for the active scope.",
    "get_contextual_demand_explanation": "Read deterministic explanatory facts from the active forecast data, including calendar events/SNAP timing when available.",
    "get_planning_context_advice": "Read one combined planning packet: forecast explanation, recent actual-vs-expected history, holiday/event/SNAP context, and bounded future advice.",
    "get_demand_coverage": "Read per-category demand-coverage unit figures (expected, conservative 90% ceiling, stress 95%) for the active scope. These are demand to plan to cover, not purchase or reorder quantities.",
    "get_metric_definition": "Explain one registered forecasting or exposure metric in planner-facing language.",
    "get_store_summary_scoped": "Read demand and exposure summary rows restricted to the active store.",
    "get_store_review_queue_scoped": "Read top item/store review rows restricted to the active store.",
    "get_category_summary_for_store_scoped": "Read top-level category summaries restricted to the active store.",
    "get_item_store_detail_scoped": "Read forecast, uncertainty, and exposure details for the active item/store pair.",
}


def _compact_records(frame: pd.DataFrame, limit: int = 10) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    compact = frame.head(limit).copy()
    for column in compact.columns:
        if pd.api.types.is_float_dtype(compact[column]):
            compact[column] = compact[column].round(4)
    return compact.where(pd.notna(compact), None).to_dict(orient="records")


def _scoped_payload(scope: ContextScope, records: list[dict[str, Any]]) -> dict[str, Any]:
    return {"scope": scope.as_dict(), "records": records, "calendar_context": _calendar_context(scope)}


def get_metric_definition(metric_name: str) -> dict[str, str]:
    return {"metric_name": metric_name, "definition": METRIC_DEFINITIONS.get(metric_name, "No definition is registered.")}


def get_portfolio_snapshot(run_id: str) -> dict[str, Any]:
    return {"scope": {"scope_type": "portfolio", "run_id": run_id}, "records": _compact_records(repo.get_portfolio_snapshot(run_id), 10)}


def get_store_summary(run_id: str, store_id: str | None = None) -> list[dict[str, Any]]:
    return _compact_records(repo.get_store_summary(run_id, store_id), 10)


def get_category_summary(run_id: str, store_id: str | None = None) -> list[dict[str, Any]]:
    return _compact_records(repo.get_category_summary(run_id, store_id), 10)


def get_store_review_queue(run_id: str, store_id: str | None = None, top_k: int = 10) -> list[dict[str, Any]]:
    return _compact_records(repo.get_review_queue(run_id, store_id, top_k), top_k)


def get_item_store_detail(run_id: str, store_id: str, item_id: str) -> list[dict[str, Any]]:
    return _compact_records(repo.get_item_store(run_id, store_id, item_id), 5)


def get_contextual_demand_explanation_scoped(scope: ContextScope) -> dict[str, Any]:
    if scope.scope_type == "item_store":
        if not scope.store_id or not scope.item_id:
            raise PermissionError("Item-store scope requires store_id and item_id.")
        records = get_item_store_detail(scope.run_id, scope.store_id, scope.item_id)
        return _scoped_payload(scope, [_item_explanation(records[0])] if records else [])
    if scope.scope_type == "store":
        store_records = get_store_summary(scope.run_id, scope.store_id)
        category_records = get_category_summary(scope.run_id, scope.store_id)
        review_records = get_store_review_queue(scope.run_id, scope.store_id, 5)
        return _scoped_payload(
            scope,
            [
                _scope_explanation(
                    "store",
                    store_records,
                    category_records=category_records,
                    review_records=review_records,
                )
            ],
        )
    if scope.scope_type == "model_trust":
        return _scoped_payload(scope, [_model_trust_explanation()])
    portfolio_records = get_portfolio_snapshot(scope.run_id).get("records", [])
    store_records = get_store_summary(scope.run_id)
    category_records = get_category_summary(scope.run_id)
    review_records = get_store_review_queue(scope.run_id, None, 5)
    return _scoped_payload(
        scope,
        [
            _scope_explanation(
                "portfolio",
                portfolio_records,
                store_records=store_records,
                category_records=category_records,
                review_records=review_records,
            )
        ],
    )


def get_planning_context_advice_scoped(scope: ContextScope) -> dict[str, Any]:
    forecast_context = get_contextual_demand_explanation_scoped(scope)
    history_context = _safe_history_context(scope)
    calendar_context = _calendar_context(scope)
    playbook = None if scope.scope_type == "model_trust" else get_revenue_exposure_playbook_scoped(scope)
    return {
        "scope": scope.as_dict(),
        "forecast_context": forecast_context.get("records", []),
        "history_context": history_context,
        "calendar_context": calendar_context,
        "future_advice": _future_advice(scope, forecast_context.get("records", []), history_context, calendar_context, playbook),
        "revenue_exposure_playbook": playbook,
        "limitations": [
            "Advice is limited to forecast-backed review actions.",
            "Inventory, margin, promotion calendar, lead time, stock position, and elasticity data are not available.",
            "Calendar events and SNAP flags are timing context, not proof of causal demand lift.",
        ],
    }


def get_demand_coverage_scoped(scope: ContextScope) -> dict[str, Any]:
    """Per-category demand-coverage unit figures for the active scope.

    Returns expected (q50), conservative (90% ceiling), and stress (95%) units to plan
    to cover — explicitly NOT purchase or reorder quantities.
    """
    store_id = scope.store_id if scope.scope_type in {"store", "item_store"} else None
    records = _compact_records(repo.get_category_demand_coverage(scope.run_id, store_id), 10)
    categories = [
        {
            "category": row.get("cat_id"),
            "expected_units": row.get("expected_units_h4"),
            "conservative_90_ceiling_units": row.get("conservative_90_units_h4"),
            "stress_95_ceiling_units": row.get("stress_95_units_h4"),
            "upside_buffer_units": row.get("upside_90_buffer_units_h4"),
            "n_item_store_rows": row.get("n_item_store_rows"),
        }
        for row in records
    ]
    return {
        "scope": scope.as_dict(),
        "horizon_weeks": scope.horizon_weeks or 4,
        "coverage_basis": "calibrated cumulative demand over the horizon",
        "categories": categories,
        "caveat": (
            "These are demand-coverage figures, not purchase or reorder quantities. "
            "To convert to an order quantity, subtract current on-hand and in-transit stock "
            "and apply a service-level policy, none of which this system has."
        ),
    }


def get_store_summary_scoped(scope: ContextScope) -> dict[str, Any]:
    return _scoped_payload(scope, get_store_summary(scope.run_id, scope.store_id))


def get_store_review_queue_scoped(scope: ContextScope, top_k: int = 10) -> dict[str, Any]:
    return _scoped_payload(scope, get_store_review_queue(scope.run_id, scope.store_id, top_k))


def get_category_summary_for_store_scoped(scope: ContextScope) -> dict[str, Any]:
    return _scoped_payload(scope, get_category_summary(scope.run_id, scope.store_id))


def get_item_store_detail_scoped(scope: ContextScope) -> dict[str, Any]:
    if not scope.store_id or not scope.item_id:
        raise PermissionError("Item-store scope requires store_id and item_id.")
    return _scoped_payload(scope, get_item_store_detail(scope.run_id, scope.store_id, scope.item_id))


def get_revenue_exposure_playbook_scoped(scope: ContextScope) -> dict[str, Any]:
    if scope.scope_type == "item_store":
        if not scope.store_id or not scope.item_id:
            raise PermissionError("Item-store scope requires store_id and item_id.")
        return build_revenue_exposure_playbook(
            scope,
            item_records=get_item_store_detail(scope.run_id, scope.store_id, scope.item_id),
        )
    if scope.scope_type == "store":
        return build_revenue_exposure_playbook(
            scope,
            category_records=_compact_records(repo.get_revenue_exposure_category_inputs(scope.run_id, scope.store_id), 20),
        )
    return build_revenue_exposure_playbook(
        scope,
        category_records=_compact_records(repo.get_revenue_exposure_category_inputs(scope.run_id), 30),
    )


def _item_explanation(row: dict[str, Any]) -> dict[str, Any]:
    expected_units = _value(row, "q50")
    upper_90_units = _value(row, "upper_90_cqr_h4", "upper_90_cqr")
    upper_95_units = _value(row, "upper_95_cqr_h4", "upper_95_cqr")
    upside_units = _value(row, "calibrated_90_upside_unit_exposure_h4", "calibrated_90_upside_unit_exposure")
    upside_value = _value(row, "calibrated_90_upside_value_exposure_h4", "calibrated_90_upside_value_exposure")
    facts = [
        _fact("expected demand", expected_units, "units"),
        _fact("90% demand ceiling", upper_90_units, "units"),
        _fact("worst-case ceiling", upper_95_units, "units"),
        _fact("upside buffer", upside_units, "units"),
        _fact("upside buffer value", upside_value, "currency"),
    ]
    drivers = _driver_text(row)
    actual = _value(row, "actual_cumulative_demand")
    if actual is not None:
        drivers.append(f"Known actual demand is {actual}, so the forecast can be compared to realized demand.")
    return {
        "explanation_level": "item_store",
        "store_id": row.get("store_id"),
        "item_id": row.get("item_id"),
        "category": row.get("cat_id"),
        "department": row.get("dept_id"),
        "key_facts": [fact for fact in facts if fact["value"] is not None],
        "drivers": drivers,
        "source_record": row,
        "recommended_supporting_tools": ["get_planning_context_advice", "get_metric_definition"],
    }


def _scope_explanation(
    level: str,
    records: list[dict[str, Any]],
    *,
    store_records: list[dict[str, Any]] | None = None,
    category_records: list[dict[str, Any]] | None = None,
    review_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    primary = records[0] if records else {}
    top_store = (store_records or [None])[0] if store_records else None
    top_category = (category_records or [None])[0] if category_records else None
    facts = [
        _fact("expected demand value", _value(primary, "sum_q50_value_h4"), "currency"),
        _fact("90% demand ceiling value", _value(primary, "sum_upper_90_cqr_value_h4"), "currency"),
        _fact("worst-case ceiling value", _value(primary, "sum_upper_95_cqr_value_h4"), "currency"),
        _fact("upside buffer value", _value(primary, "sum_calibrated_90_upside_value_exposure_h4"), "currency"),
        _fact("worst-case upside buffer value", _value(primary, "sum_calibrated_95_upside_value_exposure_h4"), "currency"),
        _fact("item-store rows", _value(primary, "n_item_store_rows"), "count"),
        _fact("review flagged rows", _value(primary, "n_review_flagged_rows"), "count"),
    ]
    drivers: list[str] = []
    if top_store:
        drivers.append(
            f"{top_store.get('store_id')} is the highest visible store by upside buffer value in the retrieved summary."
        )
    if top_category:
        drivers.append(
            f"{top_category.get('cat_id')} is the highest visible top-level category by upside buffer value."
        )
    if primary.get("top_category_by_exposure"):
        drivers.append(f"{primary.get('top_category_by_exposure')} is the top category by exposure for this store.")
    if review_records:
        drivers.append("The review queue provides the highest-priority item/store rows supporting the summary.")
    return {
        "explanation_level": level,
        "key_facts": [fact for fact in facts if fact["value"] is not None],
        "drivers": drivers,
        "primary_summary_record": primary,
        "top_store_record": top_store,
        "top_category_record": top_category,
        "top_review_records": review_records or [],
        "recommended_supporting_tools": ["get_planning_context_advice", "get_revenue_exposure_playbook"],
    }


def _model_trust_explanation() -> dict[str, Any]:
    return {
        "explanation_level": "model_trust",
        "drivers": ["Use planner-facing forecast, history, and calendar context for demand explanations."],
        "recommended_supporting_tools": ["get_planning_context_advice", "get_metric_definition"],
    }


def _value(row: dict[str, Any], *columns: str) -> Any:
    for column in columns:
        value = row.get(column)
        if value is not None and not pd.isna(value):
            return value
    return None


def _fact(label: str, value: Any, unit: str) -> dict[str, Any]:
    return {"label": label, "value": value, "unit": unit}


def _driver_text(row: dict[str, Any]) -> list[str]:
    drivers: list[str] = []
    if row.get("demand_segment"):
        drivers.append(f"Demand pattern is {row.get('demand_segment')}.")
    if row.get("zero_share_segment"):
        drivers.append(f"Zero-sales pattern is {row.get('zero_share_segment')}.")
    if bool(row.get("review_needed")) is True:
        reason = row.get("review_reason") or "the row is flagged for planner review."
        drivers.append(f"Planner review is flagged because: {reason}")
    elif row.get("review_reason"):
        drivers.append(f"Review reason context: {row.get('review_reason')}")
    if row.get("sell_price_at_origin"):
        drivers.append(f"Origin-week selling price is {row.get('sell_price_at_origin')}.")
    return drivers


def _calendar_context(scope: ContextScope) -> dict[str, Any]:
    try:
        return repo.get_calendar_event_context(
            scope.run_id,
            forecast_origin_week=scope.forecast_origin_week,
            horizon_weeks=scope.horizon_weeks,
            store_id=scope.store_id,
        )
    except Exception as exc:
        return {
            "run_id": scope.run_id,
            "forecast_origin_week": scope.forecast_origin_week,
            "horizon_weeks": scope.horizon_weeks,
            "calendar_available": False,
            "events": [],
            "snap_summary": {},
            "notes": [f"Calendar event context is unavailable: {exc}"],
        }


def _safe_history_context(scope: ContextScope) -> dict[str, Any]:
    try:
        return repo.get_historical_demand_context(
            scope.run_id,
            forecast_origin_week=scope.forecast_origin_week,
            horizon_weeks=scope.horizon_weeks,
            store_id=scope.store_id,
            item_id=scope.item_id,
        )
    except Exception as exc:
        return {
            "run_id": scope.run_id,
            "forecast_origin_week": scope.forecast_origin_week,
            "horizon_weeks": scope.horizon_weeks,
            "history_available": False,
            "history_scope": scope.scope_type,
            "summary": {"n_periods": 0, "direction": "unavailable"},
            "records": [],
            "notes": [f"Historical actual-vs-expected context is unavailable: {exc}"],
        }


def _future_advice(
    scope: ContextScope,
    forecast_records: list[dict[str, Any]],
    history_context: dict[str, Any],
    calendar_context: dict[str, Any],
    playbook: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    advice: list[dict[str, Any]] = []
    if scope.scope_type == "item_store":
        advice.extend(_advice_from_item_context(forecast_records, history_context, calendar_context))
    if playbook:
        advice.extend(_advice_from_playbook(playbook))
    if scope.scope_type == "model_trust":
        advice.append(
            {
                "action_label": "monitor_only",
                "timeframe": f"next {scope.horizon_weeks or 4} weeks",
                "rationale": "Use planner-facing forecast, history, and calendar context; do not turn it into replenishment advice.",
                "evidence": ["model_trust_scope"],
            }
        )
    if not advice:
        advice.append(
            {
                "action_label": "monitor_only",
                "timeframe": f"next {scope.horizon_weeks or 4} weeks",
                "rationale": "No stronger action is supported by the retrieved forecast, history, and calendar context.",
                "evidence": ["combined_context"],
            }
        )
    return advice[:5]


def _advice_from_playbook(playbook: dict[str, Any]) -> list[dict[str, Any]]:
    advice: list[dict[str, Any]] = []
    for scenario in playbook.get("scenarios", []):
        scenario_name = scenario.get("scenario_name")
        actions = scenario.get("category_actions") or []
        if not actions:
            continue
        action = actions[0]
        advice.append(
            {
                "scenario": scenario_name,
                "action_label": action.get("action_label", "monitor_only"),
                "level": action.get("level", "category"),
                "category": action.get("category"),
                "timeframe": "next forecast horizon",
                "rationale": action.get("reason") or scenario.get("objective"),
                "evidence": [
                    f"exposure_share={action.get('exposure_share')}",
                    f"q90_upside_value_exposure_h4={action.get('q90_upside_value_exposure_h4')}",
                ],
            }
        )
    return advice


def _advice_from_item_context(
    forecast_records: list[dict[str, Any]],
    history_context: dict[str, Any],
    calendar_context: dict[str, Any],
) -> list[dict[str, Any]]:
    if not forecast_records:
        return []
    context = forecast_records[0]
    source = context.get("source_record", {})
    action_label = "availability_review" if bool(source.get("review_needed")) else "monitor_only"
    evidence = []
    for fact in context.get("key_facts", []):
        if fact.get("label") in {"expected demand", "upside buffer", "upside buffer value"}:
            evidence.append(f"{fact.get('label')}={fact.get('value')}")
    history_direction = (history_context.get("summary") or {}).get("direction")
    if history_direction and history_direction != "no_history":
        evidence.append(f"history_direction={history_direction}")
    if calendar_context.get("events"):
        event_names = [event.get("event_name") for event in calendar_context.get("events", [])[:3]]
        evidence.append(f"calendar_events={event_names}")
    return [
        {
            "action_label": action_label,
            "level": "item_store",
            "store_id": context.get("store_id"),
            "item_id": context.get("item_id"),
            "timeframe": "next forecast horizon",
            "rationale": "Review this item-store with recent history and calendar timing in view; do not convert the buffer into a reorder quantity.",
            "evidence": evidence,
        }
    ]


def allowed_tool_names(scope: ContextScope) -> list[str]:
    return list(scoped_tool_functions(scope).keys())


def scoped_tool_functions(scope: ContextScope) -> dict[str, Callable[..., dict[str, Any]]]:
    if scope.scope_type == "item_store":
        def item_detail() -> dict[str, Any]:
            return get_item_store_detail_scoped(scope)

        def metric_definition(metric_name: str = "calibrated_90_upside_value_exposure") -> dict[str, str]:
            return get_metric_definition(metric_name)

        def revenue_exposure_playbook() -> dict[str, Any]:
            return get_revenue_exposure_playbook_scoped(scope)

        def contextual_demand_explanation() -> dict[str, Any]:
            return get_contextual_demand_explanation_scoped(scope)

        def planning_context_advice() -> dict[str, Any]:
            return get_planning_context_advice_scoped(scope)

        return {
            "get_item_store_detail_scoped": _named_tool("get_item_store_detail_scoped", item_detail),
            "get_planning_context_advice": _named_tool("get_planning_context_advice", planning_context_advice),
            "get_contextual_demand_explanation": _named_tool("get_contextual_demand_explanation", contextual_demand_explanation),
            "get_revenue_exposure_playbook": _named_tool("get_revenue_exposure_playbook", revenue_exposure_playbook),
            "get_metric_definition": _named_tool("get_metric_definition", metric_definition),
        }
    if scope.scope_type == "store":
        def store_summary() -> dict[str, Any]:
            return get_store_summary_scoped(scope)

        def store_review_queue(top_k: int = 10) -> dict[str, Any]:
            return get_store_review_queue_scoped(scope, top_k)

        def store_category_summary() -> dict[str, Any]:
            return get_category_summary_for_store_scoped(scope)

        def metric_definition(metric_name: str = "calibrated_90_upside_value_exposure") -> dict[str, str]:
            return get_metric_definition(metric_name)

        def revenue_exposure_playbook() -> dict[str, Any]:
            return get_revenue_exposure_playbook_scoped(scope)

        def contextual_demand_explanation() -> dict[str, Any]:
            return get_contextual_demand_explanation_scoped(scope)

        def planning_context_advice() -> dict[str, Any]:
            return get_planning_context_advice_scoped(scope)

        def demand_coverage() -> dict[str, Any]:
            return get_demand_coverage_scoped(scope)

        return {
            "get_store_summary_scoped": _named_tool("get_store_summary_scoped", store_summary),
            "get_store_review_queue_scoped": _named_tool("get_store_review_queue_scoped", store_review_queue),
            "get_planning_context_advice": _named_tool("get_planning_context_advice", planning_context_advice),
            "get_demand_coverage": _named_tool("get_demand_coverage", demand_coverage),
            "get_contextual_demand_explanation": _named_tool("get_contextual_demand_explanation", contextual_demand_explanation),
            "get_revenue_exposure_playbook": _named_tool("get_revenue_exposure_playbook", revenue_exposure_playbook),
            "get_category_summary_for_store_scoped": _named_tool("get_category_summary_for_store_scoped", store_category_summary),
            "get_metric_definition": _named_tool("get_metric_definition", metric_definition),
        }
    if scope.scope_type == "model_trust":
        def metric_definition(metric_name: str = "upper_90_cqr") -> dict[str, str]:
            return get_metric_definition(metric_name)

        def contextual_demand_explanation() -> dict[str, Any]:
            return get_contextual_demand_explanation_scoped(scope)

        def planning_context_advice() -> dict[str, Any]:
            return get_planning_context_advice_scoped(scope)

        return {
            "get_planning_context_advice": _named_tool("get_planning_context_advice", planning_context_advice),
            "get_contextual_demand_explanation": _named_tool("get_contextual_demand_explanation", contextual_demand_explanation),
            "get_metric_definition": _named_tool("get_metric_definition", metric_definition),
        }
    def portfolio_snapshot() -> dict[str, Any]:
        return get_portfolio_snapshot(scope.run_id)

    def store_summary() -> dict[str, Any]:
        return _scoped_payload(scope, get_store_summary(scope.run_id))

    def category_summary() -> dict[str, Any]:
        return _scoped_payload(scope, get_category_summary(scope.run_id))

    def store_review_queue(top_k: int = 10) -> dict[str, Any]:
        return _scoped_payload(scope, get_store_review_queue(scope.run_id, None, top_k))

    def metric_definition(metric_name: str = "calibrated_90_upside_value_exposure") -> dict[str, str]:
        return get_metric_definition(metric_name)

    def revenue_exposure_playbook() -> dict[str, Any]:
        return get_revenue_exposure_playbook_scoped(scope)

    def contextual_demand_explanation() -> dict[str, Any]:
        return get_contextual_demand_explanation_scoped(scope)

    def planning_context_advice() -> dict[str, Any]:
        return get_planning_context_advice_scoped(scope)

    def demand_coverage() -> dict[str, Any]:
        return get_demand_coverage_scoped(scope)

    return {
        "get_portfolio_snapshot": _named_tool("get_portfolio_snapshot", lambda: _scoped_payload(scope, portfolio_snapshot()["records"])),
        "get_store_summary": _named_tool("get_store_summary", store_summary),
        "get_category_summary": _named_tool("get_category_summary", category_summary),
        "get_store_review_queue": _named_tool("get_store_review_queue", store_review_queue),
        "get_planning_context_advice": _named_tool("get_planning_context_advice", planning_context_advice),
        "get_demand_coverage": _named_tool("get_demand_coverage", demand_coverage),
        "get_contextual_demand_explanation": _named_tool("get_contextual_demand_explanation", contextual_demand_explanation),
        "get_revenue_exposure_playbook": _named_tool("get_revenue_exposure_playbook", revenue_exposure_playbook),
        "get_metric_definition": _named_tool("get_metric_definition", metric_definition),
    }


def scoped_langchain_tools(
    scope: ContextScope,
    on_call: Callable[[str, dict[str, Any], dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    functions = scoped_tool_functions(scope)
    if on_call is not None:
        functions = {name: _instrument_tool(name, func, on_call) for name, func in functions.items()}
    return {
        name: _to_langchain_tool(name, func)
        for name, func in functions.items()
    }


def _named_tool(name: str, func: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    func.__name__ = name
    func.__qualname__ = name
    func.__doc__ = TOOL_DESCRIPTIONS.get(name, f"Scoped Demand Risk Analyst tool: {name}.")
    return func


def _instrument_tool(
    name: str,
    func: Callable[..., dict[str, Any]],
    on_call: Callable[[str, dict[str, Any], dict[str, Any]], None],
) -> Callable[..., dict[str, Any]]:
    def instrumented(*args: Any, **kwargs: Any) -> dict[str, Any]:
        result = func(*args, **kwargs)
        on_call(name, kwargs, result)
        return result

    instrumented.__name__ = name
    instrumented.__qualname__ = name
    instrumented.__doc__ = func.__doc__
    instrumented.__annotations__ = getattr(func, "__annotations__", {})
    instrumented.__signature__ = signature(func)  # type: ignore[attr-defined]
    return instrumented


def _to_langchain_tool(name: str, func: Callable[..., dict[str, Any]]) -> Any:
    from langchain_core.tools import StructuredTool

    return StructuredTool.from_function(
        func,
        name=name,
        description=TOOL_DESCRIPTIONS.get(name, func.__doc__ or name),
    )
