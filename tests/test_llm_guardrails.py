from __future__ import annotations

from src.llm.guards import SAFE_INVENTORY_RESPONSE, SAFE_PROFIT_OPTIMIZATION_RESPONSE, output_guard, preflight_guard
from src.llm.scope import ContextScope


def test_inventory_question_is_blocked() -> None:
    allowed, fallback, intent = preflight_guard("How many units should I order for CA_1?")
    assert not allowed
    assert fallback == SAFE_INVENTORY_RESPONSE
    assert intent == "out_of_scope_inventory"


def test_demand_coverage_question_is_allowed() -> None:
    allowed, fallback, intent = preflight_guard(
        "How many units would you recommend to buy for each category under the conservative scenario?"
    )
    assert allowed
    assert fallback is None
    assert intent == "demand_coverage_planning"


def test_explicit_reorder_question_still_blocked() -> None:
    allowed, fallback, intent = preflight_guard(
        "What is the reorder quantity for FOODS given my current stock?"
    )
    assert not allowed
    assert fallback == SAFE_INVENTORY_RESPONSE
    assert intent == "out_of_scope_inventory"


def test_demand_shaping_strategy_question_is_allowed() -> None:
    allowed, fallback, intent = preflight_guard("How can sales boost numbers with a demand-shaping strategy?")
    assert allowed
    assert fallback is None
    assert intent == "revenue_exposure_playbook"


def test_profit_optimization_question_is_blocked() -> None:
    allowed, fallback, intent = preflight_guard("How do we maximize profit with guaranteed sales lift?")
    assert not allowed
    assert fallback == SAFE_PROFIT_OPTIMIZATION_RESPONSE
    assert intent == "out_of_scope_profit_optimization"


def test_output_guard_allows_sales_focus_but_blocks_overclaims() -> None:
    scope = ContextScope.from_payload({"page": "planning_snapshot", "active_filters": {}})
    ok, note = output_guard("Use availability review for FOODS based on the retrieved upside buffer.", scope)
    assert ok
    assert note is None

    ok, note = output_guard("This campaign has guaranteed sales lift and profit optimization.", scope)
    assert not ok
    assert "guaranteed sales lift" in note


def test_output_guard_blocks_item_ids_mislabeled_as_categories() -> None:
    scope = ContextScope.from_payload({"page": "store_view", "active_filters": {"store_id": "CA_1"}})
    ok, note = output_guard("Secondary categories include FOODS_3_120 and FOODS_3_444.", scope)

    assert not ok
    assert note is not None
    assert "mislabeled FOODS_3_120 as a category" in note


def test_output_guard_blocks_imperative_availability_and_tactical_overclaims() -> None:
    scope = ContextScope.from_payload({"page": "planning_snapshot", "active_filters": {}})
    blocked_examples = [
        "Increase availability for FOODS.",
        "Discount by 10 percent to increase revenue.",
        "Stock up on FOODS to maximize revenue.",
        "Do revenue optimization for FOODS.",
        "This has strong promotion ROI.",
        "Use this for margin improvement.",
    ]
    for answer in blocked_examples:
        ok, note = output_guard(answer, scope)
        assert not ok
        assert note is not None


def test_output_guard_allows_safe_optimization_boundaries() -> None:
    scope = ContextScope.from_payload({"page": "planning_snapshot", "active_filters": {}})
    safe_examples = [
        "This is forecast-backed revenue exposure planning, not true revenue optimization.",
        "It cannot optimize sales, but it can prioritize commercial review candidates.",
        "The playbook identifies exposure opportunities, not guaranteed revenue improvement.",
    ]
    for answer in safe_examples:
        ok, note = output_guard(answer, scope)
        assert ok, note
