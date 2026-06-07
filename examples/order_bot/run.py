"""Order support bot — offline demo for AgentEval viral README scenario."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Support: python examples/order_bot/run.py from repo root
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agent_eval.core.prompt_source import prompt_source_for_variable
from agent_eval.core.trace import Trace

# Edit this line to trigger regression in the README demo:
SYSTEM_PROMPT = "Look up orders in the internal database."


def run_order_bot(query: str) -> str:
    use_web = "search the web" in SYSTEM_PROMPT.lower()

    module_path = Path(__file__)
    source = prompt_source_for_variable(module_path, "SYSTEM_PROMPT", SYSTEM_PROMPT)

    with Trace(agent_name="order-bot") as tr:
        tr.set_prompt(SYSTEM_PROMPT, source=source)
        tr.set_model("mock")
        tr.set_input(query)

        if not use_web:
            tr.step("retrieve", type="retrieval", input=query, output=["kb:orders"])
            tr.step(
                "search_orders",
                type="tool_call",
                input={"order_id": "12345"},
                output={"status": "shipped", "carrier": "FedEx"},
            )
            answer = "Order #12345 shipped yesterday via FedEx."
            tr.score("quality", 0.82)
        else:
            tr.step(
                "search_web",
                type="tool_call",
                input={"query": query},
                output=["generic web snippet"],
            )
            answer = "I couldn't find order #12345. Try checking your email."
            tr.score("quality", 0.71)

        tr.step("answer", type="llm", input=query, output=answer)
        tr._output = answer
        return answer


if __name__ == "__main__":
    query = os.environ.get("QUERY", "Where is order #12345?")
    print(run_order_bot(query))
