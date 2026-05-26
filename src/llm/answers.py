from __future__ import annotations

from src.llm.scope import ContextScope


def scope_prompt_for(scope: ContextScope) -> str:
    from src.llm.prompts import scope_prompt

    return scope_prompt(scope.scope_type, scope.store_id, scope.item_id)


def standard_limitations() -> list[str]:
    return [
        "Forecasts are cumulative over h=4, not week-by-week.",
        "This is demand-risk review, not a replenishment recommendation.",
    ]
