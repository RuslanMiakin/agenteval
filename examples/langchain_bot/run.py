"""LangChain-style runnable demo — offline mock, no API key."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agent_eval.integrations.langchain import create_langchain_handler


def _mock_llm_response() -> object:
    gen = type("G", (), {"text": "ok"})()
    return type("R", (), {"generations": [[gen]]})()


class MockRunnable:
    """Minimal LangChain-like runnable for offline demos."""

    def invoke(self, input: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
        callbacks = list((config or {}).get("callbacks") or [])
        for handler in callbacks:
            handler.on_chain_start({"name": "order_chain"}, input)
            handler.on_tool_start({"name": "search_orders"}, str(input))
            handler.on_tool_end('{"status": "shipped"}')
            handler.on_llm_end(_mock_llm_response())
            handler.on_chain_end({"answer": "Order #12345 shipped yesterday."})
        return {"answer": "Order #12345 shipped yesterday."}


def main() -> None:
    runnable = MockRunnable()
    handler = create_langchain_handler("order-bot-langchain", auto_check=False)
    runnable.invoke({"query": "Where is order #12345?"}, config={"callbacks": [handler]})
    print("Captured LangChain-style run for order-bot-langchain")


if __name__ == "__main__":
    main()
