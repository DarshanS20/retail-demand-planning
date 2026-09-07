from __future__ import annotations

from src.llm.guards import output_guard
from src.llm.scope import ContextScope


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
