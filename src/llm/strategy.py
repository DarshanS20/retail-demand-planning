from __future__ import annotations

from typing import Any, Iterable

import pandas as pd

from src.llm.scope import ContextScope


ALLOWED_ACTION_LABELS = {
    "availability_review",
    "commercial_review_candidate",
    "targeted_demand_test",
    "monitor_only",
    "deprioritize",
}

BLOCKED_ACTIONS = [
    "exact order quantities",
    "replenishment timing",
    "inventory allocation",
    "stockout probabilities",
    "supplier decisions",
    "price-change advice",
    "discount percentages",
    "promotion ROI",
    "margin improvement",
    "guaranteed sales lift",
    "profit optimization",
    "true revenue-improvement claims",
]

STANDARD_PLAYBOOK_LIMITATIONS = [
    "This is not a replenishment quantity, promotion ROI, revenue lift, or profit recommendation.",
    "Inventory, margin, promotion calendar, lead time, stock position, and elasticity data are not available.",
]

PRODUCT_HIERARCHY = {
    "category_level": "cat_id: FOODS, HOUSEHOLD, HOBBIES",
    "department_level": "dept_id: examples include FOODS_3, HOUSEHOLD_1, HOBBIES_2",
    "item_level": "item_id: examples include FOODS_3_120",
}


def build_revenue_exposure_playbook(
    scope: ContextScope,
    *,
    category_records: Iterable[dict[str, Any]] | None = None,
    item_records: Iterable[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build deterministic commercial-review scenarios from scoped h=4 forecast records."""
    if item_records is not None and scope.scope_type == "item_store":
        categories = _category_rows_from_item_records(item_records)
    else:
        categories = _category_rows(category_records or [])

    return {
        "scope": _playbook_scope(scope),
        "scenarios": [
            _scenario(
                name="Conservative",
                scenario_type="conservative",
                objective="Prioritize categories with high expected 4-week demand value and lower uncertainty.",
                rows=_rank_categories(categories, _conservative_score, "conservative_score"),
                role_for_rank=_conservative_role,
                action_for_row=_conservative_action,
                reason_for_row=_conservative_reason,
                risk_note="This scenario favors forecast-backed demand value over high-uncertainty upside.",
            ),
            _scenario(
                name="Growth",
                scenario_type="upside_exposure",
                objective="Prioritize categories with high 4-week upside revenue exposure.",
                rows=_rank_categories(categories, _growth_score, "growth_score"),
                role_for_rank=_growth_role,
                action_for_row=_growth_action,
                reason_for_row=_growth_reason,
                risk_note="Upside exposure indicates forecast-backed demand potential, not guaranteed revenue lift.",
            ),
            _scenario(
                name="Test",
                scenario_type="targeted_test",
                objective="Identify categories with non-negligible exposure but higher uncertainty or intermittent behavior.",
                rows=_rank_categories(categories, _test_score, "test_score"),
                role_for_rank=lambda _rank, _row: "targeted_test",
                action_for_row=_test_action,
                reason_for_row=_test_reason,
                risk_note="Test candidates should be reviewed cautiously because uncertainty is higher.",
            ),
        ],
        "blocked_actions": BLOCKED_ACTIONS,
    }


def _playbook_scope(scope: ContextScope) -> dict[str, Any]:
    return {
        "run_id": scope.run_id,
        "scope_type": scope.scope_type,
        "store_id": scope.store_id,
        "item_id": scope.item_id,
        "cat_id": scope.cat_id,
        "dept_id": scope.dept_id,
        "horizon": scope.horizon_weeks or 4,
        "product_hierarchy": PRODUCT_HIERARCHY,
    }


def _category_rows(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [_normalize_category_record(record) for record in records]
    total_exposure = sum(_number(row, "q90_upside_value_exposure_h4") or 0.0 for row in rows)
    for row in rows:
        exposure = _number(row, "q90_upside_value_exposure_h4") or 0.0
        row["exposure_share"] = (exposure / total_exposure) if total_exposure > 0 else 0.0
    return rows


def _category_rows_from_item_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    frame = pd.DataFrame(list(records))
    if frame.empty:
        return []
    if "cat_id" not in frame:
        frame["cat_id"] = "selected_item"
    if "dept_id" not in frame:
        frame["dept_id"] = None
    grouped = []
    for cat_id, group in frame.groupby("cat_id", dropna=False):
        grouped.append(
            {
                "category": cat_id or "selected_item",
                "cat_id": cat_id or "selected_item",
                "q50_value_h4": _sum_column(group, "q50_value_h4"),
                "upper_90_cqr_value_h4": _sum_column(group, "upper_90_cqr_value_h4"),
                "upper_95_cqr_value_h4": _sum_column(group, "upper_95_cqr_value_h4"),
                "q90_upside_value_exposure_h4": _sum_column(group, "calibrated_90_upside_value_exposure_h4"),
                "q95_stress_value_exposure_h4": _sum_column(group, "calibrated_95_upside_value_exposure_h4"),
                "review_flagged_rows": int(group.get("review_needed", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()),
                "intermittent_rows": _segment_count(group, "demand_segment", "intermittent"),
                "high_zero_rows": _segment_count(group, "zero_share_segment", "high_zero"),
                "interval_width_h4": _interval_width(group),
                "n_item_store_rows": int(len(group)),
                "top_departments": _top_departments(group),
            }
        )
    return _category_rows(grouped)


def _normalize_category_record(record: dict[str, Any]) -> dict[str, Any]:
    q50_value = _number(record, "q50_value_h4", "sum_q50_value_h4") or 0.0
    upper_90_value = _number(record, "upper_90_cqr_value_h4", "sum_upper_90_cqr_value_h4") or 0.0
    upper_95_value = _number(record, "upper_95_cqr_value_h4", "sum_upper_95_cqr_value_h4") or 0.0
    q90_upside = _number(record, "q90_upside_value_exposure_h4", "sum_calibrated_90_upside_value_exposure_h4") or max(0.0, upper_90_value - q50_value)
    q95_stress = _number(record, "q95_stress_value_exposure_h4", "sum_calibrated_95_upside_value_exposure_h4") or max(0.0, upper_95_value - q50_value)
    interval_width = _number(record, "interval_width_h4", "avg_interval_width_h4") or max(0.0, upper_90_value - q50_value)
    category = str(record.get("category") or record.get("cat_id") or "unknown")
    top_departments = record.get("top_departments")
    if isinstance(top_departments, str):
        top_departments = [top_departments]
    return {
        "category": category,
        "q50_value_h4": q50_value,
        "upper_90_cqr_value_h4": upper_90_value,
        "upper_95_cqr_value_h4": upper_95_value,
        "q90_upside_value_exposure_h4": q90_upside,
        "q95_stress_value_exposure_h4": q95_stress,
        "review_flagged_rows": int(_number(record, "review_flagged_rows", "n_review_flagged_rows") or 0),
        "intermittent_rows": int(_number(record, "intermittent_rows") or 0),
        "high_zero_rows": int(_number(record, "high_zero_rows") or 0),
        "interval_width_h4": interval_width,
        "n_item_store_rows": int(_number(record, "n_item_store_rows") or 0),
        "top_departments": top_departments or [],
        "store_id": record.get("store_id"),
        "dept_id": record.get("dept_id"),
    }


def _scenario(
    *,
    name: str,
    scenario_type: str,
    objective: str,
    rows: list[dict[str, Any]],
    role_for_rank: Any,
    action_for_row: Any,
    reason_for_row: Any,
    risk_note: str,
) -> dict[str, Any]:
    actions = []
    for idx, row in enumerate(rows[:3], start=1):
        action_label = action_for_row(row)
        if action_label not in ALLOWED_ACTION_LABELS:
            action_label = "monitor_only"
        actions.append(
            {
                "level": "category",
                "category": row["category"],
                "cat_id": row["category"],
                "role": role_for_rank(idx, row),
                "action_label": action_label,
                "rank": idx,
                "exposure_share": round(float(row.get("exposure_share", 0.0)), 4),
                "q50_value_h4": round(float(row.get("q50_value_h4", 0.0)), 4),
                "q90_upside_value_exposure_h4": round(float(row.get("q90_upside_value_exposure_h4", 0.0)), 4),
                "q95_stress_value_exposure_h4": round(float(row.get("q95_stress_value_exposure_h4", 0.0)), 4),
                "review_flagged_rows": int(row.get("review_flagged_rows", 0)),
                "top_departments": row.get("top_departments", []),
                "department_examples": row.get("top_departments", []),
                "reason": reason_for_row(row),
            }
        )
    return {
        "scenario_name": name,
        "scenario_type": scenario_type,
        "objective": objective,
        "category_actions": actions,
        "risk_notes": [risk_note],
        "limitations": STANDARD_PLAYBOOK_LIMITATIONS,
    }


def _rank_categories(rows: list[dict[str, Any]], scorer: Any, score_key: str) -> list[dict[str, Any]]:
    if not rows:
        return []
    scored = []
    for row in rows:
        copy = dict(row)
        copy[score_key] = scorer(row, rows)
        scored.append(copy)
    return sorted(scored, key=lambda row: (row[score_key], row["q90_upside_value_exposure_h4"]), reverse=True)


def _conservative_score(row: dict[str, Any], rows: list[dict[str, Any]]) -> float:
    return (
        0.45 * _percentile(row, rows, "q50_value_h4")
        + 0.25 * _percentile(row, rows, "review_flagged_rows")
        + 0.20 * _stability_score(row)
        + 0.10 * float(row.get("exposure_share", 0.0))
        - 0.20 * _uncertainty_ratio(row)
    )


def _growth_score(row: dict[str, Any], rows: list[dict[str, Any]]) -> float:
    return (
        0.40 * _percentile(row, rows, "q90_upside_value_exposure_h4")
        + 0.25 * _percentile(row, rows, "q95_stress_value_exposure_h4")
        + 0.15 * _percentile(row, rows, "review_flagged_rows")
        + 0.10 * float(row.get("exposure_share", 0.0))
        + 0.10 * _stability_score(row)
    )


def _test_score(row: dict[str, Any], rows: list[dict[str, Any]]) -> float:
    return (
        0.30 * _percentile(row, rows, "q95_stress_value_exposure_h4")
        + 0.25 * _flag_score(row, "intermittent_rows")
        + 0.20 * _flag_score(row, "high_zero_rows")
        + 0.15 * _percentile(row, rows, "interval_width_h4")
        + 0.10 * min(1.0, float(row.get("exposure_share", 0.0)) / 0.10)
    )


def _conservative_action(row: dict[str, Any]) -> str:
    if _uncertainty_ratio(row) > 0.75:
        return "monitor_only"
    return "availability_review"


def _growth_action(row: dict[str, Any]) -> str:
    if float(row.get("exposure_share", 0.0)) >= 0.10:
        return "commercial_review_candidate"
    return "monitor_only"


def _test_action(row: dict[str, Any]) -> str:
    if _flag_score(row, "intermittent_rows") > 0 or _flag_score(row, "high_zero_rows") > 0 or _uncertainty_ratio(row) >= 0.5:
        return "targeted_demand_test"
    return "monitor_only"


def _conservative_role(rank: int, _row: dict[str, Any]) -> str:
    return "primary_focus" if rank == 1 else "secondary_focus"


def _growth_role(rank: int, _row: dict[str, Any]) -> str:
    return "primary_growth_focus" if rank == 1 else "secondary_growth_focus"


def _conservative_reason(row: dict[str, Any]) -> str:
    return "High expected 4-week demand value with relatively manageable uncertainty."


def _growth_reason(row: dict[str, Any]) -> str:
    if float(row.get("exposure_share", 0.0)) >= 0.10:
        return "Meaningful share of 4-week upside revenue exposure in the active scope."
    return "Non-leading exposure that should be monitored rather than omitted."


def _test_reason(row: dict[str, Any]) -> str:
    if _flag_score(row, "intermittent_rows") > 0 or _flag_score(row, "high_zero_rows") > 0:
        return "Intermittent or high-zero demand behavior makes this suitable for cautious targeted review."
    return "Higher uncertainty relative to expected value makes this a cautious review candidate."


def _percentile(row: dict[str, Any], rows: list[dict[str, Any]], key: str) -> float:
    values = sorted(float(other.get(key, 0.0)) for other in rows)
    value = float(row.get(key, 0.0))
    if not values or max(values) == min(values):
        return 1.0 if value > 0 else 0.0
    below_or_equal = sum(1 for other in values if other <= value)
    return (below_or_equal - 1) / (len(values) - 1)


def _stability_score(row: dict[str, Any]) -> float:
    penalty = min(1.0, _uncertainty_ratio(row))
    if _flag_score(row, "intermittent_rows") > 0:
        penalty += 0.25
    if _flag_score(row, "high_zero_rows") > 0:
        penalty += 0.25
    return max(0.0, 1.0 - min(1.0, penalty))


def _uncertainty_ratio(row: dict[str, Any]) -> float:
    q50 = float(row.get("q50_value_h4", 0.0))
    upside = float(row.get("q90_upside_value_exposure_h4", 0.0))
    if q50 <= 0:
        return 1.0 if upside > 0 else 0.0
    return max(0.0, upside / q50)


def _flag_score(row: dict[str, Any], key: str) -> float:
    count = float(row.get(key, 0.0))
    total = float(row.get("n_item_store_rows", 0.0))
    if total <= 0:
        return 1.0 if count > 0 else 0.0
    return min(1.0, count / total)


def _number(row: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        value = row.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def _sum_column(frame: pd.DataFrame, column: str) -> float:
    if column not in frame:
        return 0.0
    return float(pd.to_numeric(frame[column], errors="coerce").fillna(0).sum())


def _segment_count(frame: pd.DataFrame, column: str, needle: str) -> int:
    if column not in frame:
        return 0
    return int(frame[column].fillna("").astype(str).str.lower().str.contains(needle).sum())


def _interval_width(frame: pd.DataFrame) -> float:
    upper = _sum_column(frame, "upper_90_cqr_h4")
    lower = _sum_column(frame, "lower_90_cqr_h4")
    return max(0.0, upper - lower)


def _top_departments(frame: pd.DataFrame) -> list[str]:
    if "dept_id" not in frame:
        return []
    value_column = "calibrated_90_upside_value_exposure_h4"
    if value_column not in frame:
        return [str(value) for value in frame["dept_id"].dropna().unique()[:2]]
    grouped = (
        frame.assign(_value=pd.to_numeric(frame[value_column], errors="coerce").fillna(0))
        .groupby("dept_id", dropna=True)["_value"]
        .sum()
        .sort_values(ascending=False)
    )
    return [str(value) for value in grouped.head(2).index]
