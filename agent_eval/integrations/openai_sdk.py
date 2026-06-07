from __future__ import annotations

import time
from typing import Any

from agent_eval.core.models import StepType
from agent_eval.core.trace import Trace


def instrument_openai(client: Any, *, agent_name: str, auto_check: bool = True) -> Any:
    """Wrap OpenAI client chat.completions.create."""

    completions = client.chat.completions
    if not hasattr(completions, "create"):
        raise TypeError("Expected OpenAI client with chat.completions.create")

    original_create = completions.create

    def create(*args: Any, **kwargs: Any) -> Any:
        messages = kwargs.get("messages") or (args[0] if args else [])
        model = kwargs.get("model", "unknown")
        with Trace(agent_name=agent_name, auto_check=auto_check) as tr:
            tr.set_model(str(model))
            tr.set_input(messages)
            for msg in messages or []:
                if isinstance(msg, dict) and msg.get("role") == "system":
                    tr.set_prompt(str(msg.get("content", "")))
            started = time.perf_counter()
            response = original_create(*args, **kwargs)
            latency = int((time.perf_counter() - started) * 1000)
            content = response.choices[0].message.content
            tool_calls = getattr(response.choices[0].message, "tool_calls", None)
            if tool_calls:
                for call in tool_calls:
                    fn = call.function
                    trace_name = getattr(fn, "name", "tool_call")
                    tr.step(
                        trace_name,
                        type=StepType.TOOL_CALL,
                        input=getattr(fn, "arguments", None),
                        output=None,
                    )
            tr.step(
                "chat.completions",
                type=StepType.LLM,
                input=messages,
                output=content,
                latency_ms=latency,
            )
            tr._output = content
            return response

    completions.create = create  # type: ignore[method-assign]
    return client
