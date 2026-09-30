from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from src.llm.context import build_chain_context
from src.llm import chains
from src.llm import tools as llm_tools
from src.llm.output_schemas import AnalystAnswer
from src.llm.scope import ContextScope
from src.llm.tools import allowed_tool_names, scoped_langchain_tools, scoped_tool_functions


def test_llm_folder_has_explicit_langchain_modules() -> None:
    for module in ["answers.py", "chains.py", "context.py", "output_schemas.py", "langsmith.py", "strategy.py", "tools.py"]:
        assert Path("src/llm", module).exists()
    assert not Path("src/llm/fallbacks.py").exists()
    assert not Path("src/llm/ollama_client.py").exists()
    assert not Path("src/llm/explain_metrics.py").exists()
    assert not Path("src/llm/tool_registry.py").exists()


def test_chains_module_uses_required_langchain_primitives() -> None:
    source = Path("src/llm/chains.py").read_text()
    for token in [
        "create_agent",
        "ToolStrategy",
        "ChatOllama",
        "demand-risk.agent",
        "preflight_guard",
        "scope_preflight_guard",
        "output_guard",
    ]:
        assert token in source
    assert "RunnableLambda" not in source
    assert "run_fallback_graph" not in source


def test_output_schema_only_exposes_agent_answer_contract() -> None:
    assert AnalystAnswer(answer="ok").answer == "ok"
    source = Path("src/llm/output_schemas.py").read_text()
    assert "IntentResult" not in source
    assert "ContextPlan" not in source
    assert "GuardrailResult" not in source


def test_prompt_names_playbook_and_product_hierarchy_plainly() -> None:
    from src.llm.prompts import SYSTEM_ANALYST_PROMPT

    source = SYSTEM_ANALYST_PROMPT
    assert "Call it \"the revenue exposure playbook\", not \"the retrieved playbook\"" in source
    assert "\"category\" means top-level product category only: FOODS, HOUSEHOLD, or HOBBIES" in source
    assert "FOODS_3_120-style IDs as items, not categories" in source
    assert "get_planning_context_advice" in source
    assert "actual-vs-expected history" in source
    assert "calendar context" in source


def test_context_builder_preserves_page_scope() -> None:
    context = build_chain_context(
        {
            "page": "store_view",
            "question": "Which SKUs drive exposure?",
            "active_filters": {"store_id": "CA_1", "forecast_origin_week": 11608, "horizon_weeks": 4},
        }
    )
    assert context["scope"].scope_type == "store"
    assert context["scope"].store_id == "CA_1"
    assert "CA_1" in context["active_scope"]


def test_scoped_tools_filter_to_allowed_scope() -> None:
    scope = ContextScope.from_payload({"page": "item_store_view", "active_filters": {"store_id": "CA_1", "item_id": "FOODS_1_001"}})
    assert "get_item_store_detail_scoped" in allowed_tool_names(scope)
    assert "get_revenue_exposure_playbook" in allowed_tool_names(scope)
    assert "get_planning_context_advice" in allowed_tool_names(scope)
    assert "get_contextual_demand_explanation" in allowed_tool_names(scope)
    assert "get_calendar_event_context" not in allowed_tool_names(scope)
    assert "get_calibration_summary" not in allowed_tool_names(scope)
    assert "get_model_run_summary" not in allowed_tool_names(scope)
    assert "get_item_store_model_lineage_scoped" not in allowed_tool_names(scope)
    assert "get_store_review_queue_scoped" not in allowed_tool_names(scope)


def test_scoped_tools_are_langchain_structured_tools_with_context_hidden() -> None:
    scope = ContextScope.from_payload({"page": "item_store_view", "active_filters": {"store_id": "CA_1", "item_id": "FOODS_1_001"}})
    tools = scoped_langchain_tools(scope)

    metric_tool = tools["get_metric_definition"]
    assert metric_tool.name == "get_metric_definition"
    assert "metric_name" in metric_tool.args
    assert "scope" not in metric_tool.args
    assert "forecasting or exposure metric" in metric_tool.description
    assert "90% upper bound" in metric_tool.invoke({"metric_name": "upper_90_cqr"})["definition"]


def test_contextual_demand_payload_includes_calendar_context(monkeypatch) -> None:
    captured = {}

    def fake_calendar_context(run_id, forecast_origin_week=None, horizon_weeks=None, store_id=None):
        captured.update(
            {
                "run_id": run_id,
                "forecast_origin_week": forecast_origin_week,
                "horizon_weeks": horizon_weeks,
                "store_id": store_id,
            }
        )
        return {"events": [{"event_name": "Thanksgiving"}], "snap_summary": {"CA": {"snap_days_in_target_period": 5}}}

    monkeypatch.setattr(llm_tools.repo, "get_calendar_event_context", fake_calendar_context)
    monkeypatch.setattr(
        llm_tools,
        "get_store_summary",
        lambda *_args: [{"store_id": "CA_1", "sum_q50_value_h4": 1000.0}],
    )
    monkeypatch.setattr(llm_tools, "get_category_summary", lambda *_args: [])
    monkeypatch.setattr(llm_tools, "get_store_review_queue", lambda *_args: [])
    scope = ContextScope.from_payload(
        {
            "page": "store_view",
            "run_id": "run_1",
            "active_filters": {"store_id": "CA_1", "forecast_origin_week": 11543, "horizon_weeks": 4},
        }
    )

    result = llm_tools.scoped_tool_functions(scope)["get_contextual_demand_explanation"]()

    assert captured == {
        "run_id": "run_1",
        "forecast_origin_week": 11543,
        "horizon_weeks": 4,
        "store_id": "CA_1",
    }
    assert result["calendar_context"]["events"][0]["event_name"] == "Thanksgiving"


def test_planning_context_advice_combines_forecast_history_calendar_and_advice(monkeypatch) -> None:
    scope = ContextScope.from_payload(
        {
            "page": "item_store_view",
            "run_id": "run_1",
            "active_filters": {
                "store_id": "CA_1",
                "item_id": "FOODS_1_001",
                "forecast_origin_week": 11543,
                "horizon_weeks": 4,
            },
        }
    )

    monkeypatch.setattr(
        llm_tools,
        "get_item_store_detail",
        lambda *_args: [
            {
                "store_id": "CA_1",
                "item_id": "FOODS_1_001",
                "cat_id": "FOODS",
                "dept_id": "FOODS_1",
                "q50": 100.0,
                "upper_90_cqr_h4": 150.0,
                "calibrated_90_upside_unit_exposure_h4": 50.0,
                "calibrated_90_upside_value_exposure_h4": 125.0,
                "review_needed": True,
                "review_reason": "High value exposure",
            }
        ],
    )
    monkeypatch.setattr(
        llm_tools.repo,
        "get_historical_demand_context",
        lambda *_args, **_kwargs: {
            "history_available": True,
            "summary": {"n_periods": 3, "direction": "running_above_expected"},
            "records": [{"forecast_origin_week": 11542, "actual_units": 120.0, "expected_units": 100.0}],
        },
    )
    monkeypatch.setattr(
        llm_tools.repo,
        "get_calendar_event_context",
        lambda *_args, **_kwargs: {
            "events": [{"event_name": "Thanksgiving"}],
            "snap_summary": {"CA": {"snap_days_in_target_period": 3}},
        },
    )

    result = llm_tools.scoped_tool_functions(scope)["get_planning_context_advice"]()

    assert result["forecast_context"][0]["key_facts"][0]["label"] == "expected demand"
    assert result["history_context"]["summary"]["direction"] == "running_above_expected"
    assert result["calendar_context"]["events"][0]["event_name"] == "Thanksgiving"
    assert result["future_advice"][0]["action_label"] in {"availability_review", "commercial_review_candidate"}


def test_agent_graph_returns_structured_answer_without_local_fallback(monkeypatch) -> None:
    class FakeAgent:
        def invoke(self, payload, config=None):
            assert payload["messages"][0]["content"] == "Summarize CA_1."
            return {
                "structured_response": chains.AnalystAnswer(
                    answer="CA_1 has forecast-backed exposure over the next 4 weeks.",
                    limitations=[],
                    numbers_used=[],
                    scope_references=["store"],
                ),
                "messages": [],
            }

    monkeypatch.setattr(chains, "preflight_guard", lambda question, **kwargs: (True, None, "planning_summary"))
    monkeypatch.setattr(chains, "_ensure_ollama_reachable", lambda ollama_url, model_name: None)
    monkeypatch.setattr(chains, "_create_analyst_agent", lambda llm, tools, scope: FakeAgent())

    result = chains.run_analyst_graph(
        {
            "page": "store_view",
            "question": "Summarize CA_1.",
            "active_filters": {"store_id": "CA_1"},
        }
    )

    assert result["guardrail_status"] == "passed"
    assert result["answer"] == "CA_1 has forecast-backed exposure over the next 4 weeks."


def test_structured_answer_accepts_langchain_tool_call_shape() -> None:
    message = SimpleNamespace(
        tool_calls=[
            {
                "name": "AnalystAnswer",
                "args": {
                    "answer": "Demand risk is concentrated in CA stores.",
                    "limitations": [],
                    "numbers_used": ["sum_q50_value_h4"],
                    "scope_references": ["planning_snapshot"],
                },
            }
        ]
    )

    answer = chains._structured_answer({"messages": [message]})

    assert answer.answer == "Demand risk is concentrated in CA stores."
    assert answer.numbers_used == ["sum_q50_value_h4"]


def test_structured_answer_rejects_unstructured_content() -> None:
    import pytest

    for text in ["Demand risk is elevated.", '{"answer":"unvalidated"}', '```json\n{"answer":"unvalidated"}\n```']:
        with pytest.raises(chains.LangChainUnavailable, match="did not return a structured"):
            chains._structured_answer({"messages": [SimpleNamespace(content=text)]})


def test_tool_registry_preserves_scope_binding_and_public_arguments(monkeypatch) -> None:
    monkeypatch.setattr(llm_tools, "get_store_review_queue", lambda run, store, top_k: [{"store_id": store, "limit": top_k}])
    ca = ContextScope.from_payload({"page": "store_view", "active_filters": {"store_id": "CA_1"}})
    tx = ContextScope.from_payload({"page": "store_view", "active_filters": {"store_id": "TX_1"}})
    ca_tools = scoped_langchain_tools(ca)
    tx_tools = scoped_langchain_tools(tx)
    for tool in ca_tools.values():
        assert "scope" not in tool.args
        assert "store_id" not in tool.args
    queue = ca_tools["get_store_review_queue_scoped"]
    assert queue.args["top_k"]["type"] == "integer"
    assert queue.invoke({"top_k": 3})["records"] == [{"store_id": "CA_1", "limit": 3}]
    assert tx_tools["get_store_review_queue_scoped"].invoke({})["records"][0]["store_id"] == "TX_1"


def test_repair_uses_shared_policy_and_active_scope() -> None:
    from src.llm.policy import ANSWER_POLICY
    captured = []
    class Model:
        def invoke(self, prompt):
            captured.append(prompt)
            return SimpleNamespace(content="Repaired answer")
    for page, filters, expected in [
        ("planning_snapshot", {}, "across the portfolio"),
        ("item_store_view", {"store_id": "CA_1", "item_id": "FOODS_1_001"}, "item FOODS_1_001 in store CA_1"),
    ]:
        scope = ContextScope.from_payload({"page": page, "active_filters": filters})
        assert chains._repair_answer(Model(), "Original", "unsupported claim", scope) == "Repaired answer"
        assert ANSWER_POLICY in captured[-1]
        assert expected in captured[-1]


def test_request_cache_reuses_composite_inputs_without_sharing_mutations(monkeypatch) -> None:
    calls = []
    def explanation(scope):
        calls.append(scope.store_id)
        return {"records": [{"value": 10}]}
    monkeypatch.setattr(llm_tools, "get_contextual_demand_explanation_scoped", explanation)
    monkeypatch.setattr(llm_tools, "get_revenue_exposure_playbook_scoped", lambda scope: {"scenarios": []})
    monkeypatch.setattr(llm_tools, "_safe_history_context", lambda scope: {})
    monkeypatch.setattr(llm_tools, "_calendar_context", lambda scope: {})
    monkeypatch.setattr(llm_tools, "_future_advice", lambda *args: [])
    scope = ContextScope.from_payload({"page": "store_view", "active_filters": {"store_id": "CA_1"}})
    tools = scoped_tool_functions(scope)
    packet = tools["get_planning_context_advice"]()
    assert "revenue_exposure_playbook" not in packet
    packet["forecast_context"][0]["value"] = 999
    assert tools["get_contextual_demand_explanation"]()["records"][0]["value"] == 10
    assert calls == ["CA_1"]
    scoped_tool_functions(scope)["get_contextual_demand_explanation"]()
    assert calls == ["CA_1", "CA_1"]


def test_request_cache_distinguishes_arguments_and_retries_failures(monkeypatch) -> None:
    import pytest
    calls = []
    def queue(run, store, top_k):
        calls.append(top_k)
        if len(calls) == 1:
            raise RuntimeError("temporary database failure")
        return [{"limit": top_k}]
    monkeypatch.setattr(llm_tools, "get_store_review_queue", queue)
    scope = ContextScope.from_payload({"page": "store_view", "active_filters": {"store_id": "CA_1"}})
    tool = scoped_tool_functions(scope)["get_store_review_queue_scoped"]
    with pytest.raises(RuntimeError):
        tool()
    assert tool()["records"] == [{"limit": 10}]
    tool(top_k=10)
    tool(3)
    assert calls == [10, 10, 3]
