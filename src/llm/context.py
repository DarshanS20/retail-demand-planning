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
        "history": _normalize_history(payload.get("history")),
        "session_id": str(payload.get("session_id", "")) or None,
    }


def _normalize_history(history: Any, max_turns: int = 6) -> list[dict[str, str]]:
    """Coerce inbound history into clean role/content pairs for the agent."""
    if not isinstance(history, list):
        return []
    normalized: list[dict[str, str]] = []
    for message in history:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")
        if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
            normalized.append({"role": role, "content": content.strip()})
    return normalized[-max_turns:]
