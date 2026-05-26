from __future__ import annotations

from src.llm.guards import output_guard, scope_preflight_guard
from src.llm.prompts import ANSWER_PROMPT, SYSTEM_ANALYST_PROMPT
from src.llm.scope import ContextScope
from src.llm.tools import invoke_scoped_tool, scoped_tool_functions


def test_store_scope_blocks_portfolio_question() -> None:
    scope = ContextScope.from_payload(
        {"page": "store_view", "active_filters": {"store_id": "CA_1"}, "run_id": "latest"}
    )
    allowed, message = scope_preflight_guard(scope, "Compare CA_1 to TX_1")
    assert not allowed
    assert "CA_1" in message


def test_portfolio_scope_allows_portfolio_summary() -> None:
    scope = ContextScope.from_payload({"page": "planning_snapshot", "active_filters": {}, "run_id": "latest"})
    allowed, message = scope_preflight_guard(scope, "So summarize my portfolio")
    assert allowed
    assert message is None


def test_item_store_scope_blocks_store_wide_question() -> None:
    scope = ContextScope.from_payload(
        {
            "page": "sku_view",
            "active_filters": {"store_id": "CA_1", "item_id": "FOODS_1_001"},
            "run_id": "latest",
        }
    )
    allowed, message = scope_preflight_guard(scope, "What are the top SKUs in CA_1?")
    assert not allowed
    assert "FOODS_1_001" in message


def test_scoped_tools_by_page() -> None:
    portfolio = ContextScope.from_payload({"page": "planning_snapshot", "active_filters": {}})
    store = ContextScope.from_payload({"page": "store_view", "active_filters": {"store_id": "CA_1"}})
    item = ContextScope.from_payload(
        {"page": "item_store_view", "active_filters": {"store_id": "CA_1", "item_id": "FOODS_1_001"}}
    )

    assert "get_portfolio_snapshot" in scoped_tool_functions(portfolio)
    assert "get_revenue_exposure_playbook" in scoped_tool_functions(portfolio)
    assert "get_store_review_queue_scoped" in scoped_tool_functions(store)
    assert "get_revenue_exposure_playbook" in scoped_tool_functions(store)
    assert "get_item_store_detail_scoped" in scoped_tool_functions(item)
    assert "get_revenue_exposure_playbook" in scoped_tool_functions(item)
    assert "get_store_review_queue_scoped" not in scoped_tool_functions(item)


def test_invoke_disallows_unregistered_tool() -> None:
    scope = ContextScope.from_payload(
        {"page": "item_store_view", "active_filters": {"store_id": "CA_1", "item_id": "FOODS_1_001"}}
    )
    try:
        invoke_scoped_tool(scope, "get_store_review_queue_scoped")
    except PermissionError as exc:
        assert "not allowed" in str(exc)
    else:
        raise AssertionError("Expected item-store scope to reject store review queue tool")


def test_output_guard_rejects_scope_leak() -> None:
    scope = ContextScope.from_payload({"page": "store_view", "active_filters": {"store_id": "CA_1"}})
    ok, note = output_guard("TX_1 has higher exposure than CA_1.", scope)
    assert not ok
    assert "outside active scope" in note


def test_prompts_include_project_guardrails() -> None:
    prompt_text = SYSTEM_ANALYST_PROMPT + ANSWER_PROMPT
    assert "over the next 4 weeks" in prompt_text
    assert "revenue exposure playbook" in prompt_text
    assert "availability_review" in prompt_text
    assert "increase availability" in prompt_text
    assert "what the LLM can do" in prompt_text
    assert "reorder quantities" in prompt_text
    assert "ending with Action:" not in prompt_text
