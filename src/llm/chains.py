from __future__ import annotations

import os
from typing import Any

from src.llm.answers import scope_prompt_for, standard_limitations
from src.llm.audit import log_tool_call
from src.llm.context import build_chain_context
from src.llm.guards import output_guard, preflight_guard, scope_preflight_guard
from src.llm.langsmith import runnable_config, trace_reference
from src.llm.output_schemas import AnalystAnswer
from src.llm.prompts import SYSTEM_ANALYST_PROMPT
from src.llm.scope import ContextScope
from src.llm.tools import allowed_tool_names, scoped_langchain_tools


class LangChainUnavailable(RuntimeError):
    pass


def run_analyst_graph(payload: dict[str, object]) -> dict[str, Any]:
    context = build_chain_context(payload)
    scope: ContextScope = context["scope"]
    question = context["question"]
    session_id = context["session_id"]

    allowed, fallback, intent = preflight_guard(question)
    if not allowed:
        return _blocked_result(scope, fallback or scope.forbidden_scope_message, intent, fallback)

    in_scope, scope_fallback = scope_preflight_guard(scope, question)
    if not in_scope:
        return _blocked_result(scope, scope_fallback or scope.forbidden_scope_message, intent, "out_of_scope_cross_scope")

    model_name = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434")
    _ensure_ollama_reachable(ollama_url, model_name)

    try:
        from langchain_ollama import ChatOllama
    except Exception as exc:
        raise LangChainUnavailable(str(exc)) from exc

    tool_call_names: list[str] = []

    def record_tool_call(tool_name: str, tool_args: dict[str, Any], result: dict[str, Any]) -> None:
        tool_call_names.append(tool_name)
        log_tool_call(
            session_id=session_id,
            tool_name=tool_name,
            tool_args=tool_args,
            scope=scope.as_dict(),
            result_summary=_summarize_tool_payload(result),
            langsmith_trace_url=trace_reference(),
        )

    try:
        llm = ChatOllama(model=model_name, base_url=ollama_url, temperature=0)
        tools = list(scoped_langchain_tools(scope, on_call=record_tool_call).values())
        agent = _create_analyst_agent(llm, tools, scope)
        result = agent.invoke(
            {"messages": [{"role": "user", "content": question}]},
            config=runnable_config("demand-risk.agent", scope, intent),
        )
    except LangChainUnavailable:
        raise
    except Exception as exc:
        raise LangChainUnavailable(f"LangChain agent failed: {exc}") from exc

    answer = _structured_answer(result)
    used_tools = _dedupe(tool_call_names + _extract_used_tools(result, set(allowed_tool_names(scope))))

    ok, note = output_guard(answer.answer, scope)
    if not ok:
        guarded = AnalystAnswer(
            answer=scope.forbidden_scope_message,
            limitations=standard_limitations(),
            scope_references=[scope.scope_type],
        )
        return _result_payload(
            answer=guarded,
            used_tools=used_tools,
            guardrail_status="blocked",
            guardrail_notes=note,
            intent=intent,
            scope=scope,
        )

    return _result_payload(
        answer=answer,
        used_tools=used_tools,
        guardrail_status="passed",
        guardrail_notes="deterministic_output_guard",
        intent=intent,
        scope=scope,
    )


def _create_analyst_agent(llm: Any, tools: list[Any], scope: ContextScope) -> Any:
    try:
        from langchain.agents import create_agent
        from langchain.agents.structured_output import ToolStrategy
    except Exception as exc:
        raise LangChainUnavailable(str(exc)) from exc

    return create_agent(
        model=llm,
        tools=tools,
        response_format=ToolStrategy(
            schema=AnalystAnswer,
            tool_message_content="Analyst answer captured.",
        ),
        system_prompt=_agent_system_prompt(scope),
    )


def _agent_system_prompt(scope: ContextScope) -> str:
    return "\n\n".join(
        [
            SYSTEM_ANALYST_PROMPT,
            scope_prompt_for(scope),
            scope.active_scope_text(),
            (
                "Use the available scoped tools to retrieve demand-planning facts before answering. "
                "Use only tool-returned numbers and scope facts. Return exactly one structured AnalystAnswer."
            ),
        ]
    )


def _ensure_ollama_reachable(ollama_url: str, model_name: str) -> None:
    try:
        import requests as _requests

        _requests.get(f"{ollama_url}/api/tags", timeout=3).raise_for_status()
    except Exception as exc:
        raise LangChainUnavailable(
            f"Ollama is not reachable at {ollama_url}. "
            "Start it with `ollama serve` and ensure the model is pulled with "
            f"`ollama pull {model_name}`. Detail: {exc}"
        ) from exc


def _structured_answer(result: Any) -> AnalystAnswer:
    if not isinstance(result, dict) or "structured_response" not in result:
        raise LangChainUnavailable("LangChain agent did not return a structured_response.")
    structured = result["structured_response"]
    if isinstance(structured, AnalystAnswer):
        return structured
    try:
        return AnalystAnswer.model_validate(structured)
    except Exception as exc:
        raise LangChainUnavailable(f"LangChain agent returned invalid AnalystAnswer: {exc}") from exc


def _blocked_result(scope: ContextScope, answer_text: str, intent: str, reason: str | None) -> dict[str, Any]:
    answer = AnalystAnswer(
        answer=answer_text,
        limitations=standard_limitations(),
        scope_references=[scope.scope_type],
    )
    return _result_payload(
        answer=answer,
        used_tools=[],
        guardrail_status="blocked",
        guardrail_notes=reason,
        intent=intent,
        scope=scope,
    )


def _result_payload(
    *,
    answer: AnalystAnswer,
    used_tools: list[str],
    guardrail_status: str,
    guardrail_notes: str | None,
    intent: str,
    scope: ContextScope,
) -> dict[str, Any]:
    return {
        "answer": answer.answer,
        "limitations": answer.limitations or standard_limitations(),
        "numbers_used": answer.numbers_used,
        "scope_references": answer.scope_references,
        "used_tools": used_tools,
        "guardrail_status": guardrail_status,
        "guardrail_notes": guardrail_notes,
        "intent": intent,
        "scope": scope,
        "langsmith_trace_url": trace_reference(),
    }


def _extract_used_tools(result: Any, allowed: set[str]) -> list[str]:
    if not isinstance(result, dict):
        return []
    used: list[str] = []
    for message in result.get("messages", []):
        for call in getattr(message, "tool_calls", []) or []:
            name = call.get("name") if isinstance(call, dict) else getattr(call, "name", None)
            if name in allowed:
                used.append(name)
        name = getattr(message, "name", None)
        if name in allowed:
            used.append(name)
    return _dedupe(used)


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def _summarize_tool_payload(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict):
        records = payload.get("records")
        if isinstance(records, list):
            return {"scope": payload.get("scope"), "n_records": len(records), "records": records[:5]}
        return payload
    return {"result": payload}
