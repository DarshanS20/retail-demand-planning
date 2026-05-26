from __future__ import annotations

from typing import Any

from src.llm.scope import ContextScope


def build_chain_context(payload: dict[str, Any]) -> dict[str, Any]:
    scope = ContextScope.from_payload(payload)
    question = str(payload.get("question", "")).strip()
    return {
        "scope": scope,
        "scope_dict": scope.as_dict(),
        "active_scope": scope.active_scope_text(),
        "question": question,
        "session_id": str(payload.get("session_id", "")) or None,
    }
