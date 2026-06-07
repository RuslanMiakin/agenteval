from __future__ import annotations

import functools
import time
from typing import Any

from agent_eval.core.models import StepType
from agent_eval.core.trace import Trace

_RUN_METHODS = ("run", "run_sync", "execute", "invoke", "chat", "act")


def instrument_openclaw(agent: Any, *, agent_name: str, auto_check: bool = True) -> Any:
    """
    Instrument an OpenClaw-style agent via method wrapping.

    OpenClaw agents typically expose run/execute with optional middleware hooks.
    This adapter wraps known entry points and records steps from hook callbacks.
    """

    if hasattr(agent, "use") and callable(agent.use):
        original_use = agent.use

        def use(middleware: Any, *args: Any, **kwargs: Any) -> Any:
            wrapped = _wrap_middleware(middleware, agent_name=agent_name)
            return original_use(wrapped, *args, **kwargs)

        agent.use = use  # type: ignore[method-assign]

    for method_name in _RUN_METHODS:
        if hasattr(agent, method_name) and callable(getattr(agent, method_name)):
            _wrap_method(agent, method_name, agent_name=agent_name, auto_check=auto_check)

    return agent


def _wrap_middleware(middleware: Any, *, agent_name: str) -> Any:
    if not callable(middleware):
        return middleware

    @functools.wraps(middleware)
    def wrapped(ctx: Any, next_fn: Any, *args: Any, **kwargs: Any) -> Any:
        trace: Trace | None = getattr(ctx, "_agent_eval_trace", None)
        step_name = getattr(middleware, "__name__", "middleware")
        if trace is not None:
            started = time.perf_counter()
            result = middleware(ctx, next_fn, *args, **kwargs)
            latency = int((time.perf_counter() - started) * 1000)
            trace.step(step_name, type=StepType.CUSTOM, output=result, latency_ms=latency)
            return result
        return middleware(ctx, next_fn, *args, **kwargs)

    return wrapped


def _wrap_method(agent: Any, method_name: str, *, agent_name: str, auto_check: bool) -> None:
    original = getattr(agent, method_name)

    @functools.wraps(original)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        user_input = args[0] if args else kwargs.get("input") or kwargs.get("message")
        with Trace(agent_name=agent_name, auto_check=auto_check) as tr:
            tr.set_input(user_input)
            if hasattr(agent, "config"):
                cfg = agent.config
                prompt = getattr(cfg, "system_prompt", None) or getattr(cfg, "prompt", None)
                if isinstance(prompt, str):
                    tr.set_prompt(prompt)
            started = time.perf_counter()
            result = original(*args, **kwargs)
            latency = int((time.perf_counter() - started) * 1000)
            _record_openclaw_steps(tr, result, latency_ms=latency)
            output = getattr(result, "output", None) or getattr(result, "text", result)
            tr._output = output
            return result

    setattr(agent, method_name, wrapped)


def _record_openclaw_steps(trace: Trace, result: Any, *, latency_ms: int) -> None:
    steps = getattr(result, "steps", None)
    if isinstance(steps, list):
        for item in steps:
            if isinstance(item, dict):
                name = str(item.get("name", "step"))
                kind = str(item.get("type", "custom"))
                step_type = StepType.TOOL_CALL if "tool" in kind else StepType.LLM
                trace.step(name, type=step_type, input=item.get("input"), output=item.get("output"))
        return
    trace.step("openclaw.run", type=StepType.LLM, output=result, latency_ms=latency_ms)
