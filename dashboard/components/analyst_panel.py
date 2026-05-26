from __future__ import annotations

import uuid
from typing import Any

import pandas as pd
import requests
import streamlit as st

import os

from dashboard.data_access import API_BASE_URL, API_TIMEOUT_SECONDS

LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "300"))


DEFAULT_QUESTIONS = {
    "planning_snapshot": "Which stores or categories are driving the highest calibrated exposure?",
    "store_view": "Which SKUs are driving calibrated exposure in this store?",
    "item_store_view": "Explain this item-store forecast and calibrated interval.",
}


def render_analyst_panel(
    *,
    page: str,
    active_filters: dict[str, Any],
    default_question: str | None = None,
    enable_explain_row: bool = False,
) -> None:
    """Render the page-aware analyst UI backed by FastAPI + LangChain."""
    st.subheader("Ask Analyst")
    if not API_BASE_URL:
        st.info("Analyst is available in API-backed mode. Start FastAPI and run the dashboard with `--api-base-url http://localhost:8000`.")
        return

    _ensure_session_id()
    question_key = f"analyst_question_{page}"
    response_key = f"analyst_response_{page}"
    default_text = default_question or DEFAULT_QUESTIONS.get(page, "Summarize this calibrated demand-risk view.")

    question = st.text_area(
        "Question",
        value=st.session_state.get(question_key, default_text),
        key=question_key,
        height=90,
        help="The analyst is restricted to the active dashboard page and filters.",
    )
    left, right = st.columns([1, 3])
    with left:
        ask_clicked = st.button("Ask Analyst", key=f"ask_analyst_{page}", type="primary", use_container_width=True)
    with right:
        explain_clicked = False
        if enable_explain_row:
            explain_clicked = st.button("Explain This Row", key=f"explain_row_{page}", use_container_width=True)

    if ask_clicked:
        st.session_state[response_key] = _post_analyst_query(page, question, active_filters)
    if explain_clicked:
        st.session_state[response_key] = _post_explain_row(page, active_filters)

    response = st.session_state.get(response_key)
    if response:
        _render_response(response)
    _render_observability(page)


def _ensure_session_id() -> None:
    if "analyst_session_id" not in st.session_state:
        st.session_state["analyst_session_id"] = str(uuid.uuid4())


def _post_analyst_query(page: str, question: str, active_filters: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "run_id": "latest",
        "page": page,
        "question": question,
        "active_filters": _clean_filters(active_filters),
        "session_id": st.session_state["analyst_session_id"],
    }
    return _post_json("/analyst/query", payload)


def _post_explain_row(page: str, active_filters: dict[str, Any]) -> dict[str, Any]:
    clean = _clean_filters(active_filters)
    store_id = clean.get("store_id")
    item_id = clean.get("item_id")
    if not store_id or not item_id:
        return {
            "answer": "Select a store and item before asking for a row explanation.",
            "guardrail_status": "blocked",
            "used_tools": [],
        }
    payload = {
        "run_id": "latest",
        "page": page,
        "store_id": store_id,
        "item_id": item_id,
        "active_filters": clean,
        "session_id": st.session_state["analyst_session_id"],
    }
    return _post_json("/analyst/explain-row", payload)


def _post_json(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        response = requests.post(f"{API_BASE_URL}{path}", json=payload, timeout=LLM_TIMEOUT_SECONDS)
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        return {
            "answer": f"Analyst request failed: {exc}",
            "guardrail_status": "error",
            "used_tools": [],
        }


def _render_response(response: dict[str, Any]) -> None:
    status = str(response.get("guardrail_status", "unknown"))
    if status in {"blocked", "error"}:
        st.warning(response.get("answer", "The analyst could not answer this request."))
    else:
        st.markdown(response.get("answer", "No answer returned."))

    details = []
    tools = response.get("used_tools") or []
    if tools:
        details.append(f"Tools: {', '.join(tools)}")
    intent = response.get("intent")
    if intent:
        details.append(f"Intent: {intent}")
    event_id = response.get("event_id")
    if event_id:
        details.append(f"Audit event: {event_id}")
    trace = response.get("langsmith_trace_url")
    if trace:
        details.append(f"Trace: {trace}")
    if details:
        st.caption(" | ".join(details))

    limitations = response.get("limitations") or []
    if limitations:
        with st.expander("Analyst limitations"):
            for limitation in limitations:
                st.write(f"- {limitation}")


def _render_observability(page: str) -> None:
    with st.expander("LLM Observability", expanded=False):
        st.caption(
            "This panel shows whether the analyst API produced an audit event, which scoped tools ran, "
            "and whether LangSmith tracing was requested."
        )
        if st.button("Refresh LLM audit", key=f"refresh_llm_audit_{page}"):
            st.session_state[f"llm_audit_refresh_{page}"] = str(uuid.uuid4())
        audit = _get_json("/analyst/audit?limit=10")
        records = audit.get("records", []) if isinstance(audit, dict) else []
        if not records:
            st.write("No analyst audit events found yet. Ask the analyst a question first.")
            return
        audit_frame = pd.DataFrame(records)
        visible_columns = [
            column
            for column in [
                "created_at",
                "page",
                "question",
                "guardrail_status",
                "tools_used",
                "model_name",
                "langsmith_trace_url",
                "event_id",
            ]
            if column in audit_frame.columns
        ]
        st.dataframe(audit_frame[visible_columns], hide_index=True, use_container_width=True)
        latest = records[0]
        session_id = latest.get("session_id")
        if session_id:
            tool_payload = _get_json(f"/analyst/tool-calls?session_id={session_id}&limit=10")
            tool_records = tool_payload.get("records", []) if isinstance(tool_payload, dict) else []
            if tool_records:
                tool_frame = pd.DataFrame(tool_records)
                tool_columns = [column for column in ["created_at", "tool_name", "result_summary", "langsmith_trace_url"] if column in tool_frame.columns]
                st.caption("Recent scoped tool calls for the latest analyst session")
                st.dataframe(tool_frame[tool_columns], hide_index=True, use_container_width=True)
        st.caption(
            "LangSmith traces appear in your LangSmith project when `LANGCHAIN_TRACING_V2=true` and "
            "`LANGCHAIN_API_KEY` are set before starting FastAPI."
        )


def _get_json(path: str) -> dict[str, Any]:
    try:
        response = requests.get(f"{API_BASE_URL}{path}", timeout=API_TIMEOUT_SECONDS)
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        return {"records": [], "error": str(exc)}


def _clean_filters(filters: dict[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for key, value in filters.items():
        if value is None:
            clean[key] = None
        elif hasattr(value, "item"):
            clean[key] = value.item()
        else:
            clean[key] = value
    return clean
