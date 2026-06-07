from __future__ import annotations

import time
from typing import Any

from agent_eval.core.models import StepType
from agent_eval.core.trace import Trace


def instrument_langgraph(compiled: Any, *, agent_name: str, auto_check: bool = True) -> Any:
    """Instrument a compiled LangGraph graph (invoke/ainvoke)."""

    if hasattr(compiled, "invoke"):
        original_invoke = compiled.invoke

        def invoke(input: Any, config: Any = None, **kwargs: Any) -> Any:
            with Trace(agent_name=agent_name, auto_check=auto_check) as tr:
                tr.set_input(input)
                started = time.perf_counter()
                result = original_invoke(input, config=config, **kwargs)
                latency = int((time.perf_counter() - started) * 1000)
                _record_langgraph_result(tr, input, result, latency)
                tr._output = result
                return result

        compiled.invoke = invoke  # type: ignore[method-assign]

    if hasattr(compiled, "ainvoke"):
        original_ainvoke = compiled.ainvoke

        async def ainvoke(input: Any, config: Any = None, **kwargs: Any) -> Any:
            with Trace(agent_name=agent_name, auto_check=auto_check) as tr:
                tr.set_input(input)
                started = time.perf_counter()
                result = await original_ainvoke(input, config=config, **kwargs)
                latency = int((time.perf_counter() - started) * 1000)
                _record_langgraph_result(tr, input, result, latency)
                tr._output = result
                return result

        compiled.ainvoke = ainvoke  # type: ignore[method-assign]

    return compiled


def _record_langgraph_result(trace: Trace, input: Any, result: Any, latency_ms: int) -> None:
    if isinstance(result, dict):
        for key, value in result.items():
            step_type = StepType.RETRIEVAL if "retriev" in key.lower() else StepType.LLM
            if "tool" in key.lower():
                step_type = StepType.TOOL_CALL
            trace.step(str(key), type=step_type, input=input, output=value, latency_ms=latency_ms)
        if "messages" in result:
            trace.step("graph", type=StepType.LLM, input=input, output=result["messages"])
    else:
        trace.step("graph", type=StepType.LLM, input=input, output=result, latency_ms=latency_ms)
