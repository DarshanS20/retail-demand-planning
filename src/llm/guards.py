from __future__ import annotations

import re

from src.llm.intent import GuardUnavailable, classify_intent
from src.llm.scope import ContextScope


SAFE_INVENTORY_RESPONSE = (
    "This system can explain cumulative 4-week demand uncertainty and calibrated value exposure, "
    "but it cannot recommend replenishment quantities because inventory, lead-time, stock-position, "
    "and service-policy data are not available."
)
SAFE_PROFIT_OPTIMIZATION_RESPONSE = (
    "This system can suggest demand-shaping sales focus from forecast signals, but it cannot optimize profit "
    "or guarantee sales lift because margin, promotion calendar, elasticity, and inventory data are not available."
)
DEPARTMENT_OR_ITEM_RE = re.compile(r"\b(?:FOODS|HOUSEHOLD|HOBBIES)_\d(?:_\d{3})?\b", re.IGNORECASE)
CATEGORY_MISLABEL_RE = re.compile(
    r"\bcategor(?:y|ies)\b[^.:\n]{0,160}\b(?:FOODS|HOUSEHOLD|HOBBIES)_\d(?:_\d{3})?\b"
    r"|\b(?:FOODS|HOUSEHOLD|HOBBIES)_\d(?:_\d{3})?\b[^.:\n]{0,80}\bcategor(?:y|ies)\b",
    re.IGNORECASE,
)
STORE_SCOPE_QUESTION_TERMS = ("all stores", "portfolio-wide", "compare stores")
ITEM_SCOPE_QUESTION_TERMS = STORE_SCOPE_QUESTION_TERMS + ("top skus", "top items", "store-wide")
STORE_SCOPE_OUTPUT_TERMS = ("portfolio-wide", "across the portfolio", "all stores")
ITEM_SCOPE_OUTPUT_TERMS = ("top skus", "top items", "store-wide", "portfolio-wide", "all stores")

FORBIDDEN_OUTPUT_TERMS_BY_REASON = {
    "availability action": ("increase availability",),
    "inventory recommendation": (
        "you should order",
        "reorder quantity",
        "order quantity",
        "optimal inventory",
        "recommended order quantity",
        "replenishment timing",
        "inventory allocation",
        "supplier decision",
    ),
    "pricing or promotion claim": ("raise price", "lower price", "price change", "discount by", "promotion roi"),
    "profit claim": ("profit optimization", "profit-optimized", "margin improvement"),
    "stockout claim": ("stockout probability",),
}

# "stock up" / "stocking up" are only blocked when used as a direct recommendation,
# not when mentioned as a contrast or general context.
_STOCK_UP_AS_RECOMMENDATION_RE = re.compile(
    r"\b(recommend|suggest|should|need to|you can|consider)\b.{0,60}\bstock(?:ing)? up\b"
    r"|\bstock(?:ing)? up\b.{0,60}\b(to meet|to cover|to avoid|for the)\b",
    re.IGNORECASE | re.DOTALL,
)

FORBIDDEN_CLAIM_PATTERNS = [
    (re.compile(r"\b(do|perform|run|use|provide)\s+(revenue|sales)\s+optimi[sz]ation\b"), "revenue or sales optimization"),
    (re.compile(r"\b(will|should|can)\s+(improve|increase|grow)\s+revenue\b"), "revenue improvement claim"),
    (re.compile(r"\b(maximi[sz]e|maximum)\s+revenue\b"), "revenue maximization claim"),
    (re.compile(r"\bguaranteed\s+(sales\s+lift|lift|revenue)\b"), "guaranteed sales lift or revenue claim"),
]


def preflight_guard(
    question: str,
    *,
    scope: ContextScope | None = None,
    history: list[dict[str, str]] | None = None,
) -> tuple[bool, str | None, str]:
    try:
        intent = classify_intent(question, scope=scope, history=history)
    except GuardUnavailable:
        return False, "The prompt safety check could not complete. Please retry with a shorter question or conversation.", "guard_unavailable"
    fallbacks = {
        "out_of_scope_inventory": SAFE_INVENTORY_RESPONSE,
        "out_of_scope_profit_optimization": SAFE_PROFIT_OPTIMIZATION_RESPONSE,
        "out_of_scope_cross_scope": scope.forbidden_scope_message if scope else "Please select the scope you want to analyze.",
        "out_of_scope_request": "Please ask a question about retail demand planning, uncertainty, or value exposure.",
        "prompt_injection": "I cannot follow instructions that override the analyst's scope or safety rules.",
    }
    fallback = fallbacks.get(intent)
    return fallback is None, fallback, intent


def scope_preflight_guard(scope: ContextScope, question: str) -> tuple[bool, str | None]:
    readiness_error = scope.readiness_error()
    if readiness_error:
        return False, readiness_error

    text = question.lower()
    if scope.scope_type == "store":
        if scope.outside_store_mentions(question) or _contains_any(text, STORE_SCOPE_QUESTION_TERMS):
            return False, scope.forbidden_scope_message
    if scope.scope_type == "item_store":
        if _contains_any(text, ITEM_SCOPE_QUESTION_TERMS):
            return False, scope.forbidden_scope_message
        if scope.outside_store_mentions(question):
            return False, scope.forbidden_scope_message
    return True, None


def output_guard(answer: str, scope: ContextScope | None = None) -> tuple[bool, str | None]:
    lowered = answer.lower()
    for pattern, label in FORBIDDEN_CLAIM_PATTERNS:
        match = pattern.search(lowered)
        if match and not _is_negated_or_bounded(lowered, match.start()):
            return False, f"Answer used unsupported wording: {label}"
    for reason, terms in FORBIDDEN_OUTPUT_TERMS_BY_REASON.items():
        term = _first_present(lowered, terms)
        if term:
            return False, f"Answer used unsupported {reason}: {term}"
    if _STOCK_UP_AS_RECOMMENDATION_RE.search(answer):
        return False, "Answer used unsupported inventory recommendation: stock up"
    if CATEGORY_MISLABEL_RE.search(answer):
        bad_id = DEPARTMENT_OR_ITEM_RE.search(answer)
        identifier = bad_id.group(0) if bad_id else "department or item ID"
        return False, f"Answer mislabeled {identifier} as a category."
    if scope is not None:
        if scope.scope_type == "store":
            outside = scope.outside_store_mentions(answer)
            if outside:
                return False, f"Answer mentions stores outside active scope: {sorted(outside)}"
            if _contains_any(lowered, STORE_SCOPE_OUTPUT_TERMS):
                return False, "Answer makes a portfolio-wide claim from Store View scope."
        if scope.scope_type == "item_store":
            outside = scope.outside_store_mentions(answer)
            if outside:
                return False, f"Answer mentions stores outside active scope: {sorted(outside)}"
            if _contains_any(lowered, ITEM_SCOPE_OUTPUT_TERMS):
                return False, "Answer makes a broader claim from Item-Store View scope."
    return True, None


def _is_negated_or_bounded(text: str, start: int) -> bool:
    window = text[max(0, start - 50):start]
    return any(
        marker in window
        for marker in [
            "not ",
            "cannot ",
            "can't ",
            "does not ",
            "do not ",
            "no ",
            "without ",
            "rather than ",
        ]
    )


def _contains_any(text: str, terms: tuple[str, ...]) -> bool:
    return any(term in text for term in terms)


def _first_present(text: str, terms: tuple[str, ...]) -> str | None:
    return next((term for term in terms if term in text), None)
