from __future__ import annotations

import json
import os
import re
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


# Context window requested from Ollama. Kept as a constant so the value the model
# runs with and the value we report utilization against never drift apart.
NUM_CTX = 8192


def run_analyst_graph(payload: dict[str, object]) -> dict[str, Any]:
    context = build_chain_context(payload)
    scope: ContextScope = context["scope"]
    question = context["question"]
    history = context["history"]
    session_id = context["session_id"]

    in_scope, scope_fallback = scope_preflight_guard(scope, question)
    if not in_scope:
        return _blocked_result(scope, scope_fallback or scope.forbidden_scope_message,
                               "out_of_scope_cross_scope", "out_of_scope_cross_scope")

    allowed, fallback, intent = preflight_guard(question, scope=scope, history=history)
    if not allowed:
        return _blocked_result(scope, fallback or scope.forbidden_scope_message, intent, intent)

    model_name = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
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
        llm = ChatOllama(
            model=model_name,
            base_url=ollama_url,
            temperature=0,
            num_ctx=NUM_CTX,
            keep_alive="30m",
        )
        tools = list(scoped_langchain_tools(scope, on_call=record_tool_call).values())
        agent = _create_analyst_agent(llm, tools, scope)
        result = agent.invoke(
            {"messages": _conversation_messages(history, question)},
            config=runnable_config("demand-risk.agent", scope, intent),
        )
    except LangChainUnavailable:
        raise
    except Exception as exc:
        raise LangChainUnavailable(f"LangChain agent failed: {exc}") from exc

    _log_token_usage(result)

    answer = _structured_answer(result)
    used_tools = _dedupe(tool_call_names + _extract_used_tools(result, set(allowed_tool_names(scope))))

    ok, note = output_guard(answer.answer, scope)
    if not ok:
        # First try to repair the answer in place instead of blocking outright.
        # Most failures are wording slips (inventory/replenishment phrasing, an echoed
        # store id) that the model can fix when told exactly what tripped the guard.
        repaired_text = _repair_answer(llm, answer.answer, note, scope)
        if repaired_text:
            ok_repaired, note_repaired = output_guard(repaired_text, scope)
            if ok_repaired:
                answer = AnalystAnswer(
                    answer=repaired_text,
                    limitations=answer.limitations or standard_limitations(),
                    numbers_used=answer.numbers_used,
                    scope_references=answer.scope_references or [scope.scope_type],
                )
                return _result_payload(
                    answer=answer,
                    used_tools=used_tools,
                    guardrail_status="passed",
                    guardrail_notes=f"output_guard_repaired ({note})",
                    intent=intent,
                    scope=scope,
                )
            note = note_repaired or note

        # Use the scope message only for actual scope violations.
        # For other guard failures (inventory claims, unsupported wording, etc.)
        # show a message that explains what went wrong without implying a scope issue.
        _scope_violation_phrases = (
            "outside active scope",
            "portfolio-wide claim",
            "broader claim",
        )
        is_scope_violation = note and any(p in note.lower() for p in _scope_violation_phrases)
        if is_scope_violation:
            fallback_text = scope.forbidden_scope_message
        else:
            fallback_text = (
                "My response contained unsupported claims and was blocked. "
                "Try rephrasing your question to focus on demand uncertainty, "
                "coverage, or value exposure for the selected store and horizon."
            )
        guarded = AnalystAnswer(
            answer=fallback_text,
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


def _log_token_usage(result: Any) -> None:
    """Print per-turn context and generation usage so inference can be tuned.

    Reports peak prompt tokens (how much of NUM_CTX the prompt + tools + history
    consumed), total generated tokens, and generation speed across all LLM hops.
    Never raises — diagnostics must not break a request.
    """
    try:
        messages = result.get("messages", []) if isinstance(result, dict) else []
        peak_prompt = 0
        total_generated = 0
        gen_duration_ns = 0
        hops = 0
        for message in messages:
            meta = getattr(message, "response_metadata", None) or {}
            usage = getattr(message, "usage_metadata", None) or {}
            prompt_tokens = int(meta.get("prompt_eval_count") or usage.get("input_tokens") or 0)
            gen_tokens = int(meta.get("eval_count") or usage.get("output_tokens") or 0)
            if not prompt_tokens and not gen_tokens:
                continue
            hops += 1
            peak_prompt = max(peak_prompt, prompt_tokens)
            total_generated += gen_tokens
            gen_duration_ns += int(meta.get("eval_duration") or 0)
        if hops == 0:
            return
        pct = (peak_prompt / NUM_CTX * 100) if NUM_CTX else 0.0
        tok_per_s = (total_generated / (gen_duration_ns / 1e9)) if gen_duration_ns else 0.0
        print(
            f"[llm usage] context {peak_prompt}/{NUM_CTX} tokens ({pct:.0f}%) | "
            f"generated {total_generated} tokens at {tok_per_s:.1f} tok/s | {hops} LLM hop(s)",
            flush=True,
        )
    except Exception:
        pass


def _repair_answer(llm: Any, answer_text: str, note: str | None, scope: ContextScope) -> str | None:
    """Ask the model to rewrite a guard-blocked answer within the rules. One attempt."""
    store = scope.store_id or "the selected store"
    instruction = (
        "A compliance check blocked your previous answer.\n"
        f"Reason: {note or 'unsupported claim'}.\n\n"
        "Rewrite the answer so it passes, following ALL of these rules:\n"
        f"- Discuss only store {store}. Never name another store id or make portfolio-wide claims.\n"
        "- Do not recommend reorder quantities, replenishment, restocking, replacements, or any inventory action.\n"
        "- Do not claim revenue lift, profit, margin, or promotion ROI.\n"
        "- Use review-action framing only: availability review, commercial review, targeted demand test, monitor, or deprioritize.\n"
        "- Keep every factual number from the previous answer unchanged.\n"
        "- Return ONLY the rewritten answer text, with no preamble.\n\n"
        "Previous answer:\n"
        f"{answer_text}"
    )
    try:
        response = llm.invoke(instruction)
    except Exception:
        return None
    text = getattr(response, "content", None)
    if isinstance(text, list):
        text = _message_text(text)
    elif not isinstance(text, str):
        text = str(response)
    text = (text or "").strip()
    return text or None


def _conversation_messages(history: list[dict[str, str]], question: str) -> list[dict[str, str]]:
    """Build the message list, prepending prior turns so follow-ups have context."""
    messages: list[dict[str, str]] = []
    for turn in history:
        role = turn.get("role")
        content = turn.get("content")
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": question})
    return messages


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
    if not isinstance(result, dict):
        raise LangChainUnavailable("LangChain agent returned an unexpected result.")

    structured = result.get("structured_response")
    if structured is None:
        structured = _structured_answer_from_tool_calls(result)
    if structured is None:
        structured = _structured_answer_from_message_content(result)
    if structured is None:
        raise LangChainUnavailable("LangChain agent did not return a structured AnalystAnswer.")

    if isinstance(structured, AnalystAnswer):
        return structured
    try:
        return AnalystAnswer.model_validate(structured)
    except Exception as exc:
        raise LangChainUnavailable(f"LangChain agent returned invalid AnalystAnswer: {exc}") from exc


def _structured_answer_from_tool_calls(result: dict[str, Any]) -> Any:
    for message in reversed(result.get("messages", []) or []):
        for call in getattr(message, "tool_calls", []) or []:
            name = call.get("name") if isinstance(call, dict) else getattr(call, "name", None)
            args = call.get("args") if isinstance(call, dict) else getattr(call, "args", None)
            if name == AnalystAnswer.__name__ and args:
                return args

        additional_kwargs = getattr(message, "additional_kwargs", {}) or {}
        for call in additional_kwargs.get("tool_calls", []) or []:
            function = call.get("function", {}) if isinstance(call, dict) else {}
            if function.get("name") != AnalystAnswer.__name__:
                continue
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    return json.loads(arguments)
                except json.JSONDecodeError:
                    continue
            if isinstance(arguments, dict):
                return arguments
    return None


def _structured_answer_from_message_content(result: dict[str, Any]) -> Any:
    for message in reversed(result.get("messages", []) or []):
        text = _message_text(getattr(message, "content", None))
        if not text:
            continue
        parsed = _json_object_from_text(text)
        if parsed is not None:
            return parsed
        return {"answer": text, "limitations": standard_limitations(), "numbers_used": [], "scope_references": []}
    return None


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts).strip()
    return ""


def _json_object_from_text(text: str) -> dict[str, Any] | None:
    candidates = [text]
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        candidates.insert(0, fenced.group(1))
    inline = re.search(r"(\{.*\})", text, flags=re.DOTALL)
    if inline:
        candidates.append(inline.group(1))

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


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
