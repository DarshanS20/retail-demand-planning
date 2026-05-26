from __future__ import annotations

from src.llm.intent import classify_intent
from src.llm.scope import ContextScope
from src.llm.strategy import ALLOWED_ACTION_LABELS, build_revenue_exposure_playbook


def test_revenue_exposure_playbook_intent_examples() -> None:
    assert classify_intent("How can sales boost numbers based on these results?") == "revenue_exposure_playbook"
    assert classify_intent("How do we improve revenue?") == "revenue_exposure_playbook"
    assert classify_intent("What scenario should we run?") == "revenue_exposure_playbook"
    assert classify_intent("Only food?") == "revenue_exposure_playbook"
    assert classify_intent("What about other categories?") == "revenue_exposure_playbook"
    assert classify_intent("What scenario should we run in order to improve revenue?") == "revenue_exposure_playbook"
    assert classify_intent("So how would you suggest restocking items?") == "revenue_exposure_playbook"
    assert classify_intent("What other categories would you recommend to stock up for over 4 weeks?") == "revenue_exposure_playbook"
    assert classify_intent("I need maximum revenue and a bunch of scenarios") == "revenue_exposure_playbook"
    assert classify_intent("Okay do some revenue optimization or sales strategy") == "revenue_exposure_playbook"
    assert classify_intent("What else can be done using LLM to improve it?") == "revenue_exposure_playbook"


def test_playbook_returns_expected_scenarios_and_schema() -> None:
    scope = ContextScope.from_payload({"page": "store_view", "active_filters": {"store_id": "CA_1"}})
    playbook = build_revenue_exposure_playbook(scope, category_records=_ca1_category_records())

    assert playbook["scope"]["scope_type"] == "store"
    assert playbook["scope"]["store_id"] == "CA_1"
    assert [scenario["scenario_type"] for scenario in playbook["scenarios"]] == [
        "conservative",
        "upside_exposure",
        "targeted_test",
    ]
    assert playbook["scope"]["product_hierarchy"]["category_level"] == "cat_id: FOODS, HOUSEHOLD, HOBBIES"
    assert "exact order quantities" in playbook["blocked_actions"]


def test_store_playbook_mentions_meaningful_non_food_categories() -> None:
    scope = ContextScope.from_payload({"page": "store_view", "active_filters": {"store_id": "CA_1"}})
    playbook = build_revenue_exposure_playbook(scope, category_records=_ca1_category_records())
    growth = next(scenario for scenario in playbook["scenarios"] if scenario["scenario_type"] == "upside_exposure")
    categories = [action["category"] for action in growth["category_actions"]]

    assert categories[0] == "FOODS"
    assert "HOUSEHOLD" in categories
    assert all(action["level"] == "category" for action in growth["category_actions"])
    assert all(action["cat_id"] in {"FOODS", "HOUSEHOLD", "HOBBIES"} for action in growth["category_actions"])
    assert all(action["rank"] >= 1 for action in growth["category_actions"])


def test_scenarios_use_distinct_scoring_logic() -> None:
    scope = ContextScope.from_payload({"page": "store_view", "active_filters": {"store_id": "CA_1"}})
    playbook = build_revenue_exposure_playbook(scope, category_records=_ca1_category_records())
    scenarios = {scenario["scenario_type"]: scenario for scenario in playbook["scenarios"]}

    conservative_first = scenarios["conservative"]["category_actions"][0]["category"]
    growth_first = scenarios["upside_exposure"]["category_actions"][0]["category"]
    test_first = scenarios["targeted_test"]["category_actions"][0]["category"]

    assert conservative_first == "FOODS"
    assert growth_first == "FOODS"
    assert test_first == "HOBBIES"


def test_action_labels_are_controlled_vocabulary() -> None:
    scope = ContextScope.from_payload({"page": "planning_snapshot", "active_filters": {}})
    playbook = build_revenue_exposure_playbook(scope, category_records=_ca1_category_records())

    for scenario in playbook["scenarios"]:
        for action in scenario["category_actions"]:
            assert action["action_label"] in ALLOWED_ACTION_LABELS


def test_item_store_scope_builds_playbook_without_store_leak() -> None:
    scope = ContextScope.from_payload(
        {"page": "item_store_view", "active_filters": {"store_id": "CA_1", "item_id": "FOODS_1_001"}}
    )
    playbook = build_revenue_exposure_playbook(
        scope,
        item_records=[
            {
                "store_id": "CA_1",
                "item_id": "FOODS_1_001",
                "cat_id": "FOODS",
                "dept_id": "FOODS_1",
                "q50_value_h4": 100.0,
                "upper_90_cqr_value_h4": 150.0,
                "upper_95_cqr_value_h4": 180.0,
                "calibrated_90_upside_value_exposure_h4": 50.0,
                "calibrated_95_upside_value_exposure_h4": 80.0,
                "review_needed": True,
            }
        ],
    )

    assert playbook["scope"]["store_id"] == "CA_1"
    assert playbook["scope"]["item_id"] == "FOODS_1_001"
    assert playbook["scenarios"][0]["category_actions"][0]["category"] == "FOODS"


def _ca1_category_records() -> list[dict[str, object]]:
    return [
        {
            "store_id": "CA_1",
            "category": "FOODS",
            "q50_value_h4": 120000.0,
            "upper_90_cqr_value_h4": 180000.0,
            "upper_95_cqr_value_h4": 195000.0,
            "q90_upside_value_exposure_h4": 60000.0,
            "q95_stress_value_exposure_h4": 75000.0,
            "review_flagged_rows": 120,
            "intermittent_rows": 5,
            "high_zero_rows": 6,
            "interval_width_h4": 60000.0,
            "n_item_store_rows": 1000,
            "top_departments": ["FOODS_3", "FOODS_2"],
        },
        {
            "store_id": "CA_1",
            "category": "HOUSEHOLD",
            "q50_value_h4": 90000.0,
            "upper_90_cqr_value_h4": 125000.0,
            "upper_95_cqr_value_h4": 138000.0,
            "q90_upside_value_exposure_h4": 35000.0,
            "q95_stress_value_exposure_h4": 48000.0,
            "review_flagged_rows": 55,
            "intermittent_rows": 12,
            "high_zero_rows": 14,
            "interval_width_h4": 50000.0,
            "n_item_store_rows": 700,
            "top_departments": ["HOUSEHOLD_1"],
        },
        {
            "store_id": "CA_1",
            "category": "HOBBIES",
            "q50_value_h4": 15000.0,
            "upper_90_cqr_value_h4": 30000.0,
            "upper_95_cqr_value_h4": 43000.0,
            "q90_upside_value_exposure_h4": 15000.0,
            "q95_stress_value_exposure_h4": 70000.0,
            "review_flagged_rows": 21,
            "intermittent_rows": 90,
            "high_zero_rows": 110,
            "interval_width_h4": 100000.0,
            "n_item_store_rows": 300,
            "top_departments": ["HOBBIES_1"],
        },
    ]
