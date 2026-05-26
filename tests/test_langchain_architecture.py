from __future__ import annotations

from pathlib import Path

from src.llm.context import build_chain_context
from src.llm import chains
from src.llm.fallbacks import is_valid_playbook_answer, render_playbook_answer
from src.llm.output_schemas import ContextPlan, GuardrailResult, IntentResult
from src.llm.prompts import build_prompt_templates
from src.llm.scope import ContextScope
from src.llm.tools import allowed_tool_names, default_tools_for_intent, filter_allowed_tools, scoped_langchain_tools, tool_catalog_for_scope


def test_llm_folder_has_explicit_langchain_modules() -> None:
    for module in ["answers.py", "chains.py", "context.py", "fallbacks.py", "output_schemas.py", "langsmith.py", "strategy.py", "tools.py"]:
        assert Path("src/llm", module).exists()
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


def test_prompt_templates_use_pydantic_parsers() -> None:
    templates = build_prompt_templates()
    assert {"intent", "context", "answer", "playbook_repair", "output_guard", "parsers"}.issubset(templates)
    assert "scope_guard" not in templates
    assert templates["parsers"]["intent"].pydantic_object is IntentResult
    assert templates["parsers"]["context"].pydantic_object is ContextPlan
    assert templates["parsers"]["output_guard"].pydantic_object is GuardrailResult


def test_prompt_names_playbook_and_product_hierarchy_plainly() -> None:
    source = Path("src/llm/prompts.py").read_text()
    assert "Call it \"the revenue exposure playbook\", not \"the retrieved playbook\"" in source
    assert "\"category\" means top-level product category only: FOODS, HOUSEHOLD, or HOBBIES" in source
    assert "FOODS_3_120-style IDs as items, not categories" in source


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
    assert "get_store_review_queue_scoped" not in allowed_tool_names(scope)
    assert filter_allowed_tools(scope, ["get_store_review_queue_scoped", "get_revenue_exposure_playbook", "get_item_store_detail_scoped"]) == [
        "get_revenue_exposure_playbook",
        "get_item_store_detail_scoped"
    ]


def test_scoped_tools_are_langchain_structured_tools_with_context_hidden() -> None:
    scope = ContextScope.from_payload({"page": "item_store_view", "active_filters": {"store_id": "CA_1", "item_id": "FOODS_1_001"}})
    tools = scoped_langchain_tools(scope)

    metric_tool = tools["get_metric_definition"]
    assert metric_tool.name == "get_metric_definition"
    assert "metric_name" in metric_tool.args
    assert "scope" not in metric_tool.args
    assert "forecasting or exposure metric" in metric_tool.description
    assert "90% upper bound" in metric_tool.invoke({"metric_name": "upper_90_cqr"})["definition"]


def test_tool_catalog_exposes_descriptions_and_args_for_planner() -> None:
    scope = ContextScope.from_payload({"page": "store_view", "active_filters": {"store_id": "CA_2"}})
    catalog = tool_catalog_for_scope(scope)

    review_tool = next(tool for tool in catalog if tool["name"] == "get_store_review_queue_scoped")
    assert "description" in review_tool
    assert review_tool["args"]["top_k"]["type"] == "integer"


def test_revenue_exposure_playbook_defaults_to_playbook_tool_first() -> None:
    scope = ContextScope.from_payload({"page": "store_view", "active_filters": {"store_id": "CA_2"}})
    assert default_tools_for_intent(scope, "revenue_exposure_playbook") == ["get_revenue_exposure_playbook"]


def test_playbook_answer_validation_allows_natural_grounded_answers() -> None:
    retrieved = [
        {
            "tool": "get_revenue_exposure_playbook",
            "result": {
                "scenarios": [
                    {
                        "scenario_name": "Growth",
                        "category_actions": [
                            {"category": "FOODS", "action_label": "commercial_review_candidate"},
                            {"category": "HOUSEHOLD", "action_label": "availability_review"},
                        ],
                    }
                ]
            },
        }
    ]
    answer = (
        "For forecast-backed revenue exposure over the next 4 weeks, FOODS is the main commercial review "
        "candidate, but HOUSEHOLD also deserves availability review as a secondary category."
    )
    assert is_valid_playbook_answer(answer, retrieved)


def test_playbook_repair_prompt_is_not_in_agent_hot_path() -> None:
    templates = build_prompt_templates()
    source = Path("src/llm/chains.py").read_text()
    fallback_source = Path("src/llm/fallbacks.py").read_text()
    assert "playbook_repair" in templates
    assert "finalize_playbook_answer" not in source
    assert "repair_guarded_playbook_answer" not in source
    assert "repair_playbook_answer" in fallback_source
    assert "The answer did not use the retrieved revenue exposure playbook enough." in fallback_source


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


def test_invalid_playbook_answer_can_be_replaced_with_scenario_summary() -> None:
    scope = ContextScope.from_payload({"page": "store_view", "active_filters": {"store_id": "CA_2"}})
    bad_answer = "The provided metrics indicate high value exposure for FOODS_3_120."
    assert not is_valid_playbook_answer(bad_answer)

    answer = render_playbook_answer(
        [
            {
                "tool": "get_revenue_exposure_playbook",
                "result": {
                    "scenarios": [
                        {
                            "scenario_name": "Conservative",
                            "category_actions": [{"category": "FOODS", "action_label": "availability_review", "exposure_share": 0.6}],
                        },
                        {
                            "scenario_name": "Growth",
                            "category_actions": [{"category": "HOUSEHOLD", "action_label": "commercial_review_candidate", "exposure_share": 0.3}],
                        },
                        {
                            "scenario_name": "Test",
                            "category_actions": [{"category": "HOBBIES", "action_label": "targeted_demand_test", "exposure_share": 0.1}],
                        },
                    ],
                    "blocked_actions": ["exact order quantities"],
                },
            }
        ],
        scope,
    )

    assert "Conservative" in answer.answer
    assert "Growth" in answer.answer
    assert "Test" in answer.answer
    assert "forecast-backed revenue exposure" in answer.answer
    assert "FOODS: availability review" in answer.answer


def test_playbook_answer_validation_rejects_item_ids_as_categories() -> None:
    bad_answer = (
        "The secondary categories with significant exposure are FOODS and other high-exposure items like "
        "FOODS_3_120, FOODS_3_444, and FOODS_3_441."
    )
    retrieved = [
        {
            "tool": "get_revenue_exposure_playbook",
            "result": {
                "scenarios": [
                    {
                        "scenario_name": "Growth",
                        "category_actions": [
                            {"category": "FOODS", "action_label": "commercial_review_candidate"},
                            {"category": "HOUSEHOLD", "action_label": "availability_review"},
                        ],
                    }
                ]
            },
        }
    ]

    assert not is_valid_playbook_answer(bad_answer, retrieved)
