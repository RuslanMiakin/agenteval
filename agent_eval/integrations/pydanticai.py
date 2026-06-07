from __future__ import annotations

import time
from typing import Any

from agent_eval.core.models import StepType
from agent_eval.core.trace import Trace


def _extract_prompt(agent: Any) -> str | None:
    for attr in ("system_prompt", "_system_prompt"):
        value = getattr(agent, attr, None)
        if isinstance(value, str):
            return value
    model = getattr(agent, "model", None)
    if model is not None:
        for attr in ("system", "system_prompt"):
            value = getattr(model, attr, None)
            if isinstance(value, str):
                return value
    return None


def _extract_model_name(agent: Any) -> str | None:
    model = getattr(agent, "model", None)
    if model is None:
        return None
    for attr in ("model_name", "name"):
        value = getattr(model, attr, None)
        if isinstance(value, str):
            return value
    return type(model).__name__


def _capture_messages(trace: Trace, result: Any) -> None:
    messages_fn = getattr(result, "all_messages", None)
    if not callable(messages_fn):
        return
    try:
        messages = messages_fn()
    except Exception:
        return

    for message in messages:
        parts = getattr(message, "parts", None) or [message]
        for part in parts:
            part_type = type(part).__name__
            if "ToolCall" in part_type:
                tool_name = getattr(part, "tool_name", "tool_call")
                args = getattr(part, "args", None)
                trace.step(
                    str(tool_name),
                    type=StepType.TOOL_CALL,
                    input=args,
                    output=None,
                )
            elif "ToolReturn" in part_type:
                tool_name = getattr(part, "tool_name", "tool_return")
                content = getattr(part, "content", None)
                trace.step(
                    str(tool_name),
                    type=StepType.TOOL_CALL,
                    input=None,
                    output=content,
                )
            elif "Text" in part_type or part_type.endswith("TextPart"):
                content = getattr(part, "content", str(part))
                trace.step("llm", type=StepType.LLM, input=None, output=content)


def instrument_pydanticai(agent: Any, *, agent_name: str, auto_check: bool = True) -> Any:
    """Instrument a pydantic_ai.Agent to capture runs via AgentEval Trace."""

    if not hasattr(agent, "run_sync") and not hasattr(agent, "run"):
        raise TypeError("Expected pydantic_ai.Agent with run/run_sync methods")

    prompt = _extract_prompt(agent)
    model_name = _extract_model_name(agent)

    if hasattr(agent, "run_sync"):
        original_run_sync = agent.run_sync

        def run_sync(*args: Any, **kwargs: Any) -> Any:
            user_prompt = args[0] if args else kwargs.get("user_prompt")
            with Trace(agent_name=agent_name, auto_check=auto_check) as tr:
                if prompt:
                    tr.set_prompt(prompt)
                if model_name:
                    tr.set_model(model_name)
                tr.set_input(user_prompt)
                started = time.perf_counter()
                result = original_run_sync(*args, **kwargs)
                latency = int((time.perf_counter() - started) * 1000)
                _capture_messages(tr, result)
                output = getattr(result, "output", result)
                tr.step(
                    "answer",
                    type=StepType.LLM,
                    input=user_prompt,
                    output=output,
                    latency_ms=latency,
                )
                tr._output = output
                return result

        agent.run_sync = run_sync  # type: ignore[method-assign]

    if hasattr(agent, "run"):
        original_run = agent.run

        async def run(*args: Any, **kwargs: Any) -> Any:
            user_prompt = args[0] if args else kwargs.get("user_prompt")
            with Trace(agent_name=agent_name, auto_check=auto_check) as tr:
                if prompt:
                    tr.set_prompt(prompt)
                if model_name:
                    tr.set_model(model_name)
                tr.set_input(user_prompt)
                started = time.perf_counter()
                result = await original_run(*args, **kwargs)
                latency = int((time.perf_counter() - started) * 1000)
                _capture_messages(tr, result)
                output = getattr(result, "output", result)
                tr.step(
                    "answer",
                    type=StepType.LLM,
                    input=user_prompt,
                    output=output,
                    latency_ms=latency,
                )
                tr._output = output
                return result

        agent.run = run  # type: ignore[method-assign]

    return agent
