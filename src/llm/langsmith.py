from __future__ import annotations

import os
from typing import Any

from src.llm.scope import ContextScope


def langsmith_enabled() -> bool:
    tracing = os.getenv("LANGCHAIN_TRACING_V2", "").strip().lower() in {"1", "true", "yes"}
    return tracing and bool(os.getenv("LANGCHAIN_API_KEY", "").strip())


def trace_metadata(scope: ContextScope, intent: str | None = None, guardrail_status: str | None = None) -> dict[str, Any]:
    return {
        "scope_type": scope.scope_type,
        "page": scope.page,
        "run_id": scope.run_id,
        "store_id": scope.store_id,
        "item_id": scope.item_id,
        "intent": intent,
        "guardrail_status": guardrail_status,
        "model_name": os.getenv("OLLAMA_MODEL", "qwen2.5:3b"),
    }


def trace_reference() -> str | None:
    if not os.getenv("LANGCHAIN_TRACING_V2", "").strip().lower() in {"1", "true", "yes"}:
        return None
    project = os.getenv("LANGCHAIN_PROJECT", "demand-risk-analyst")
    if langsmith_enabled():
        return f"LangSmith project: {project}"
    return f"LangSmith tracing requested for project {project}, but LANGCHAIN_API_KEY is not set."


def runnable_config(run_name: str, scope: ContextScope, intent: str | None = None, status: str | None = None) -> dict[str, Any]:
    return {"run_name": run_name, "metadata": trace_metadata(scope, intent, status)}
