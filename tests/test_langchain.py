from __future__ import annotations

import pytest

from agent_eval.core.trace import Trace
from agent_eval.integrations.langchain import create_langchain_handler
from agent_eval.storage.memory import InMemoryBackend


class _MockRunnable:
    def invoke(self, input: dict, config: dict | None = None) -> dict:
        callbacks = list((config or {}).get("callbacks") or [])
        gen = type("G", (), {"text": "ok"})()
        llm_response = type("R", (), {"generations": [[gen]]})()
        for handler in callbacks:
            handler.on_chain_start({"name": "demo_chain"}, input)
            handler.on_tool_start({"name": "lookup"}, str(input))
            handler.on_tool_end("result")
            handler.on_llm_end(llm_response)
            handler.on_chain_end({"answer": "done"})
        return {"answer": "done"}


@pytest.mark.skipif(
    not __import__("importlib").util.find_spec("langchain_core"),
    reason="langchain-core not installed",
)
def test_langchain_handler_captures_run() -> None:
    storage = InMemoryBackend()
    original_init = Trace.__init__

    def patched_init(self, agent_name, **kwargs):
        kwargs["storage"] = storage
        kwargs["auto_check"] = False
        original_init(self, agent_name, **kwargs)

    Trace.__init__ = patched_init  # type: ignore[method-assign]
    try:
        handler = create_langchain_handler("lc-bot", auto_check=False)
        _MockRunnable().invoke({"q": "test"}, config={"callbacks": [handler]})
    finally:
        Trace.__init__ = original_init  # type: ignore[method-assign]

    runs = storage.list_runs(agent_name="lc-bot")
    assert len(runs) == 1
    steps = storage.get_steps(runs[0].id)
    assert any(s.name == "lookup" for s in steps)
