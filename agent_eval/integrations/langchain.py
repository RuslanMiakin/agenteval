from __future__ import annotations

from typing import Any

from agent_eval.core.models import StepType, utc_now_iso


def create_langchain_handler(agent_name: str, *, auto_check: bool = True) -> Any:
    """Return a LangChain callback handler that records AgentEval traces."""

    try:
        from langchain_core.callbacks.base import BaseCallbackHandler
    except ImportError as exc:
        raise ImportError("LangChain adapter requires: pip install agent-eval[langchain]") from exc

    from agent_eval.core.trace import Trace

    class AgentEvalCallbackHandler(BaseCallbackHandler):
        def __init__(self) -> None:
            super().__init__()
            self._trace: Trace | None = None

        def on_chain_start(
            self,
            serialized: dict[str, Any],
            inputs: dict[str, Any],
            **kwargs: Any,
        ) -> None:
            if self._trace is None:
                self._trace = Trace(agent_name=agent_name, auto_check=auto_check)
                self._trace.__enter__()
                self._trace.set_input(inputs)
            name = serialized.get("name") or serialized.get("id") or "chain"
            self._trace.step(str(name), type=StepType.LLM, input=inputs)

        def on_tool_start(
            self,
            serialized: dict[str, Any],
            input_str: str,
            **kwargs: Any,
        ) -> None:
            if self._trace is None:
                return
            name = serialized.get("name") or "tool"
            self._trace.step(str(name), type=StepType.TOOL_CALL, input=input_str)

        def on_tool_end(self, output: str, **kwargs: Any) -> None:
            if self._trace is None:
                return
            self._trace.step("tool_result", type=StepType.TOOL_CALL, output=output)

        def on_chain_end(self, outputs: dict[str, Any], **kwargs: Any) -> None:
            if self._trace is None:
                return
            self._trace._output = outputs
            self._trace.__exit__(None, None, None)
            self._trace = None

        def on_llm_end(self, response: Any, **kwargs: Any) -> None:
            if self._trace is None:
                return
            text = _llm_response_text(response)
            self._trace.step("llm", type=StepType.LLM, output=text, metadata={"at": utc_now_iso()})

    return AgentEvalCallbackHandler()


def instrument_langchain_runnable(
    runnable: Any,
    *,
    agent_name: str,
    auto_check: bool = True,
) -> Any:
    """Attach AgentEval callback to a LangChain runnable invoke."""

    handler = create_langchain_handler(agent_name, auto_check=auto_check)
    original_invoke = runnable.invoke

    def invoke(input: Any, config: Any = None, **kwargs: Any) -> Any:
        cfg = dict(config or {})
        callbacks = list(cfg.get("callbacks") or [])
        callbacks.append(handler)
        cfg["callbacks"] = callbacks
        return original_invoke(input, config=cfg, **kwargs)

    runnable.invoke = invoke  # type: ignore[method-assign]
    return runnable


def _llm_response_text(response: Any) -> str:
    generations = getattr(response, "generations", None)
    if generations and generations[0]:
        gen = generations[0][0]
        return getattr(gen, "text", str(gen))
    return str(response)
