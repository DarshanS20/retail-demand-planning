from __future__ import annotations

import os

from src.llm.audit import log_audit_event
from src.llm.chains import run_analyst_graph


def answer_query(payload: dict[str, object]) -> dict[str, object]:
    model_name = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    result = run_analyst_graph(payload)

    scope = result["scope"]
    event_id = log_audit_event(
        session_id=str(payload.get("session_id", "")) or None,
        run_id=scope.run_id,
        page=scope.page,
        scope=scope.as_dict(),
        question=str(payload.get("question", "")),
        answer=str(result["answer"]),
        tools_used=list(result.get("used_tools", [])),
        guardrail_status=str(result.get("guardrail_status", "unknown")),
        guardrail_notes=result.get("guardrail_notes"),
        langsmith_trace_url=result.get("langsmith_trace_url"),
        model_name=model_name,
    )
    return {
        "answer": result["answer"],
        "scope": scope.as_dict(),
        "used_tools": result.get("used_tools", []),
        "guardrail_status": result.get("guardrail_status"),
        "guardrail_notes": result.get("guardrail_notes"),
        "intent": result.get("intent"),
        "langsmith_trace_url": result.get("langsmith_trace_url"),
        "event_id": event_id,
        "limitations": result.get("limitations", []),
        "numbers_used": result.get("numbers_used", []),
        "scope_references": result.get("scope_references", []),
    }


def explain_row(payload: dict[str, object]) -> dict[str, object]:
    scoped = dict(payload)
    scoped["question"] = "Explain this item-store calibrated demand-risk row."
    scoped["page"] = scoped.get("page") or "item_store_view"
    return answer_query(scoped)
