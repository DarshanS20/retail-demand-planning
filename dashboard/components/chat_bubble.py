from __future__ import annotations

import uuid
from typing import Any

import requests
import streamlit as st

from dashboard.data_access import API_BASE_URL
from dashboard.components.analyst_panel import (
    LLM_TIMEOUT_SECONDS,
    _clean_filters,
    _post_json,
)


def render_chat_bubble(
    *,
    page: str,
    active_filters: dict[str, Any],
    enable_explain_row: bool = False,
) -> None:
    """Floating chat interface using Streamlit's native chat components.

    st.chat_input() renders a fixed input bar at the bottom of the screen
    regardless of where in the code it is called — no CSS required.
    """
    if not API_BASE_URL:
        return

    _ensure_session_id()
    history_key = f"chat_history_{page}"

    if history_key not in st.session_state:
        st.session_state[history_key] = []

    # Render existing chat history
    for message in st.session_state[history_key]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("caption"):
                st.caption(message["caption"])

    # Fixed input bar at the bottom of the screen
    prompt = st.chat_input("Ask about your forecast…")

    if prompt:
        # Capture prior turns BEFORE appending the new user message so the
        # analyst can resolve follow-ups like "Sure, give me potential actions".
        prior_history = _recent_history(st.session_state[history_key])

        # Show user message immediately
        st.session_state[history_key].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Call the analyst API
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                response = _post_json(
                    "/analyst/query",
                    {
                        "run_id": "latest",
                        "page": page,
                        "question": prompt,
                        "active_filters": _clean_filters(active_filters),
                        "session_id": st.session_state["analyst_session_id"],
                        "history": prior_history,
                    },
                )

            answer = response.get("answer", "I couldn't generate an answer.")
            status = str(response.get("guardrail_status", "unknown"))

            if status in {"blocked", "error"}:
                st.warning(answer)
            else:
                st.markdown(answer)

            tools = response.get("used_tools") or []
            caption = f"Tools used: {', '.join(tools)}" if tools else ""
            if caption:
                st.caption(caption)

        st.session_state[history_key].append({
            "role": "assistant",
            "content": answer,
            "caption": caption,
        })

    # Clear chat button — small and unobtrusive
    if st.session_state[history_key]:
        if st.button("Clear chat", key=f"clear_chat_{page}", help="Clear the conversation history"):
            st.session_state[history_key] = []
            st.rerun()


def _ensure_session_id() -> None:
    if "analyst_session_id" not in st.session_state:
        st.session_state["analyst_session_id"] = str(uuid.uuid4())


def _recent_history(messages: list[dict[str, Any]], max_turns: int = 6) -> list[dict[str, Any]]:
    """Return the last few role/content pairs for conversational context."""
    recent = messages[-max_turns:]
    return [
        {"role": message["role"], "content": message["content"]}
        for message in recent
        if message.get("role") in {"user", "assistant"} and message.get("content")
    ]
