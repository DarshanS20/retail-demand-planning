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
    "get_calibration_summary": "Read calibration, interval coverage, and uncertainty widening diagnostics for the active scope.",
    "get_model_run_summary": "Read model registry and lineage metadata for the active forecast run.",
    "get_metric_definition": "Explain one registered forecasting or exposure metric in planner-facing language.",
    "get_store_summary_scoped": "Read demand and exposure summary rows restricted to the active store.",
    "get_store_review_queue_scoped": "Read top item/store review rows restricted to the active store.",
    "get_store_calibration_summary_scoped": "Read calibration and interval diagnostics restricted to the active store.",
    "get_category_summary_for_store_scoped": "Read top-level category summaries restricted to the active store.",
    "get_item_store_detail_scoped": "Read forecast, uncertainty, and exposure details for the active item/store pair.",
    "get_item_store_model_lineage_scoped": "Read model lineage metadata for the active item/store context.",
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
    return {"scope": scope.as_dict(), "records": records}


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


def get_calibration_summary(run_id: str, store_id: str | None = None) -> list[dict[str, Any]]:
    return _compact_records(repo.get_calibration_summary(run_id, store_id), 10)


def get_model_run_summary(run_id: str = "latest") -> list[dict[str, Any]]:
    return _compact_records(repo.get_model_registry(run_id), 50)


def get_store_summary_scoped(scope: ContextScope) -> dict[str, Any]:
    return _scoped_payload(scope, get_store_summary(scope.run_id, scope.store_id))


def get_store_review_queue_scoped(scope: ContextScope, top_k: int = 10) -> dict[str, Any]:
    return _scoped_payload(scope, get_store_review_queue(scope.run_id, scope.store_id, top_k))


def get_store_calibration_summary_scoped(scope: ContextScope) -> dict[str, Any]:
    return _scoped_payload(scope, get_calibration_summary(scope.run_id, scope.store_id))


def get_category_summary_for_store_scoped(scope: ContextScope) -> dict[str, Any]:
    return _scoped_payload(scope, get_category_summary(scope.run_id, scope.store_id))


def get_item_store_detail_scoped(scope: ContextScope) -> dict[str, Any]:
    if not scope.store_id or not scope.item_id:
        raise PermissionError("Item-store scope requires store_id and item_id.")
    return _scoped_payload(scope, get_item_store_detail(scope.run_id, scope.store_id, scope.item_id))


def get_item_store_model_lineage_scoped(scope: ContextScope) -> dict[str, Any]:
    registry = repo.get_model_registry(scope.run_id)
    if scope.store_id and "store_id" in registry:
        registry = registry[registry["store_id"] == scope.store_id]
    return _scoped_payload(scope, _compact_records(registry, 10))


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


def allowed_tool_names(scope: ContextScope) -> list[str]:
    return list(scoped_tool_functions(scope).keys())


def scoped_tool_functions(scope: ContextScope) -> dict[str, Callable[..., dict[str, Any]]]:
    if scope.scope_type == "item_store":
        def item_detail() -> dict[str, Any]:
            return get_item_store_detail_scoped(scope)

        def item_lineage() -> dict[str, Any]:
            return get_item_store_model_lineage_scoped(scope)

        def metric_definition(metric_name: str = "calibrated_90_upside_value_exposure") -> dict[str, str]:
            return get_metric_definition(metric_name)

        def revenue_exposure_playbook() -> dict[str, Any]:
            return get_revenue_exposure_playbook_scoped(scope)

        return {
            "get_item_store_detail_scoped": _named_tool("get_item_store_detail_scoped", item_detail),
            "get_revenue_exposure_playbook": _named_tool("get_revenue_exposure_playbook", revenue_exposure_playbook),
            "get_item_store_model_lineage_scoped": _named_tool("get_item_store_model_lineage_scoped", item_lineage),
            "get_metric_definition": _named_tool("get_metric_definition", metric_definition),
        }
    if scope.scope_type == "store":
        def store_summary() -> dict[str, Any]:
            return get_store_summary_scoped(scope)

        def store_review_queue(top_k: int = 10) -> dict[str, Any]:
            return get_store_review_queue_scoped(scope, top_k)

        def store_calibration() -> dict[str, Any]:
            return get_store_calibration_summary_scoped(scope)

        def store_category_summary() -> dict[str, Any]:
            return get_category_summary_for_store_scoped(scope)

        def metric_definition(metric_name: str = "calibrated_90_upside_value_exposure") -> dict[str, str]:
            return get_metric_definition(metric_name)

        def revenue_exposure_playbook() -> dict[str, Any]:
            return get_revenue_exposure_playbook_scoped(scope)

        return {
            "get_store_summary_scoped": _named_tool("get_store_summary_scoped", store_summary),
            "get_store_review_queue_scoped": _named_tool("get_store_review_queue_scoped", store_review_queue),
            "get_revenue_exposure_playbook": _named_tool("get_revenue_exposure_playbook", revenue_exposure_playbook),
            "get_store_calibration_summary_scoped": _named_tool("get_store_calibration_summary_scoped", store_calibration),
            "get_category_summary_for_store_scoped": _named_tool("get_category_summary_for_store_scoped", store_category_summary),
            "get_metric_definition": _named_tool("get_metric_definition", metric_definition),
        }
    if scope.scope_type == "model_trust":
        def calibration_summary() -> dict[str, Any]:
            return _scoped_payload(scope, get_calibration_summary(scope.run_id, scope.store_id))

        def model_run_summary() -> dict[str, Any]:
            return _scoped_payload(scope, get_model_run_summary(scope.run_id))

        def metric_definition(metric_name: str = "upper_90_cqr") -> dict[str, str]:
            return get_metric_definition(metric_name)

        return {
            "get_calibration_summary": _named_tool("get_calibration_summary", calibration_summary),
            "get_model_run_summary": _named_tool("get_model_run_summary", model_run_summary),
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

    def calibration_summary() -> dict[str, Any]:
        return _scoped_payload(scope, get_calibration_summary(scope.run_id))

    def model_run_summary() -> dict[str, Any]:
        return _scoped_payload(scope, get_model_run_summary(scope.run_id))

    def metric_definition(metric_name: str = "calibrated_90_upside_value_exposure") -> dict[str, str]:
        return get_metric_definition(metric_name)

    def revenue_exposure_playbook() -> dict[str, Any]:
        return get_revenue_exposure_playbook_scoped(scope)

    return {
        "get_portfolio_snapshot": _named_tool("get_portfolio_snapshot", portfolio_snapshot),
        "get_store_summary": _named_tool("get_store_summary", store_summary),
        "get_category_summary": _named_tool("get_category_summary", category_summary),
        "get_store_review_queue": _named_tool("get_store_review_queue", store_review_queue),
        "get_revenue_exposure_playbook": _named_tool("get_revenue_exposure_playbook", revenue_exposure_playbook),
        "get_calibration_summary": _named_tool("get_calibration_summary", calibration_summary),
        "get_model_run_summary": _named_tool("get_model_run_summary", model_run_summary),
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
