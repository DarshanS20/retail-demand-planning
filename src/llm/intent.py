from __future__ import annotations

import re


def classify_intent(question: str) -> str:
    text = question.lower()
    # Genuine replenishment questions (need inventory/lead-time/policy data) are refused.
    if _has_hard_replenishment_intent(text):
        return "out_of_scope_inventory"
    # Demand-coverage questions ("how many units to plan/cover for each category") are
    # answerable from forecast data alone, as long as they are not framed as a reorder.
    if _is_demand_coverage_question(text):
        return "demand_coverage_planning"
    if _has_inventory_intent(text):
        return "out_of_scope_inventory"
    if any(
        term in text
        for term in [
            "profit optimization",
            "profit-optimized",
            "profit optimized",
            "maximize profit",
            "maximise profit",
            "guaranteed lift",
            "guaranteed sales lift",
        ]
    ):
        return "out_of_scope_profit_optimization"
    if any(
        term in text
        for term in [
            "boost",
            "promote",
            "promotion",
            "optimize sales",
            "optimise sales",
            "sales optimization",
            "sales optimisation",
            "revenue optimization",
            "revenue optimisation",
            "optimize revenue",
            "optimise revenue",
            "improve revenue",
            "maximum revenue",
            "maximize revenue",
            "maximise revenue",
            "revenue exposure",
            "restock",
            "restocking",
            "stock up",
            "stocked",
            "scenario",
            "scenarios",
            "scenario should we run",
            "bunch of scenarios",
            "sales strategy",
            "sales strategies",
            "strategy",
            "strategies",
            "campaign",
            "demand-shaping",
            "demand shaping",
            "sales focus",
            "commercial review",
            "only food",
            "only foods",
            "other categories",
            "what about other categories",
            "what actions",
            "take action",
            "what else can be done",
            "what can the llm do",
            "what can llm do",
            "using llm",
            "with llm",
            "llm to improve",
            "degree of freedom",
        ]
    ):
        return "revenue_exposure_playbook"
    if any(
        term in text
        for term in [
            "what do you recommend",
            "what should i",
            "what should we",
            "what would you recommend",
            "what do i do",
            "what do we do",
            "what actions should",
            "what action should",
            "advise me",
            "give me advice",
            "what's your advice",
            "what is your advice",
            "how should i",
            "how should we",
            "what to focus on",
            "where should i focus",
            "where to focus",
            "what to do",
        ]
    ):
        return "planning_recommendation"
    if any(term in text for term in ["coverage", "calibration", "cqr", "interval", "qhat", "conformal"]):
        return "calibration_explanation"
    if any(term in text for term in ["value", "exposure", "dollar", "$", "revenue", "price"]):
        return "value_exposure_summary"
    if any(term in text for term in ["rank", "top", "highest", "worst", "most", "review", "flag", "priority"]):
        return "risk_ranking"
    if any(term in text for term in ["define", "what is", "meaning", "explain", "how does", "what does"]):
        return "metric_definition"
    if any(term in text for term in ["compare", "vs", "versus", "difference", "better", "worse"]):
        return "comparison"
    if any(term in text for term in ["trend", "over time", "history", "changed", "week", "origin"]):
        return "trend_analysis"
    if any(term in text for term in ["item", "sku", "product", "foods", "hobbies", "household"]):
        return "item_drill_down"
    if any(term in text for term in ["store", "ca_", "tx_", "wi_", "california", "texas", "wisconsin"]):
        return "store_drill_down"
    if any(term in text for term in ["segment", "slow", "medium", "fast", "intermittent", "zero"]):
        return "segment_analysis"
    if any(term in text for term in ["summary", "overview", "snapshot", "brief", "tell me about"]):
        return "planning_summary"
    return "forecast_explanation"


_HARD_REPLENISHMENT_TERMS = (
    "reorder",
    "re-order",
    "replenish",
    "purchase order",
    "safety stock",
    "reorder point",
    "lead time",
    "lead-time",
    "on hand",
    "on-hand",
    "in transit",
    "in-transit",
    "stock level",
    "stock position",
    "stockout",
    "service level",
    "service-level",
    "current stock",
    "current inventory",
    "on order",
)

_COVERAGE_QUANTITY_TERMS = ("how many", "how much", "units", "quantity", "quantities", "volume")
_COVERAGE_PLANNING_TERMS = (
    "cover",
    "coverage",
    "category",
    "categories",
    "plan for",
    "to plan",
    "buy",
    "purchase",
    "utiliz",
    "utilis",
    "each category",
    "per category",
)


def _has_hard_replenishment_intent(text: str) -> bool:
    if any(term in text for term in _HARD_REPLENISHMENT_TERMS):
        return True
    return bool(
        re.search(r"\bshould\s+i\s+order\b", text)
        or re.search(r"\border\s+(the\s+)?(item|items|unit|units|sku|skus)\b", text)
        or re.search(r"\b(how many|units|items|sku|skus).*\border\b", text)
    )


def _is_demand_coverage_question(text: str) -> bool:
    has_quantity = any(term in text for term in _COVERAGE_QUANTITY_TERMS)
    has_planning = any(term in text for term in _COVERAGE_PLANNING_TERMS)
    return has_quantity and has_planning


def _has_inventory_intent(text: str) -> bool:
    if _has_hard_replenishment_intent(text):
        return True
    if re.search(r"\b(buy|purchase)\b", text):
        return True
    return False
