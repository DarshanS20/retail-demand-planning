from __future__ import annotations

import json
from uuid import UUID, uuid4

from src.storage.db import connect


def log_audit_event(
    *,
    session_id: str | None,
    run_id: str | None,
    page: str,
    scope: dict[str, object],
    question: str,
    answer: str,
    tools_used: list[str],
    guardrail_status: str,
    guardrail_notes: str | None = None,
    langsmith_trace_url: str | None = None,
    model_name: str | None = None,
) -> str:
    event_id = str(uuid4())
    session_uuid = session_id or str(uuid4())
    try:
        # Validate UUID strings early so Postgres UUID adaptation is predictable.
        UUID(session_uuid)
    except ValueError:
        session_uuid = str(uuid4())
    try:
        with connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO llm_audit_log (
                        event_id, session_id, run_id, page, scope_json, question,
                        answer, tools_used, guardrail_status, guardrail_notes,
                        langsmith_trace_url, model_name
                    )
                    VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        event_id,
                        session_uuid,
                        run_id,
                        page,
                        json.dumps(scope),
                        question,
                        answer,
                        tools_used,
                        guardrail_status,
                        guardrail_notes,
                        langsmith_trace_url,
                        model_name,
                    ),
                )
            conn.commit()
    except Exception:
        pass
    return event_id


def log_tool_call(
    *,
    session_id: str | None,
    tool_name: str,
    tool_args: dict[str, object],
    scope: dict[str, object],
    result_summary: dict[str, object],
    langsmith_trace_url: str | None = None,
) -> str:
    tool_call_id = str(uuid4())
    session_uuid = session_id or str(uuid4())
    try:
        UUID(session_uuid)
    except ValueError:
        session_uuid = str(uuid4())
    try:
        with connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO llm_tool_calls (
                        tool_call_id, session_id, tool_name, tool_args,
                        scope_json, result_summary, langsmith_trace_url
                    )
                    VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s)
                    """,
                    (
                        tool_call_id,
                        session_uuid,
                        tool_name,
                        json.dumps(tool_args),
                        json.dumps(scope),
                        json.dumps(result_summary),
                        langsmith_trace_url,
                    ),
                )
            conn.commit()
    except Exception:
        pass
    return tool_call_id
