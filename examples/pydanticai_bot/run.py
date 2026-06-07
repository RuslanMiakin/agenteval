"""PydanticAI order bot — offline via TestModel (no API key)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from pydantic_ai import Agent
    from pydantic_ai.models.test import TestModel
except ImportError as exc:
    raise SystemExit("Install with: pip install agent-eval[pydanticai]") from exc

import agent_eval

SYSTEM_PROMPT = "Look up orders in the internal database."


def _build_agent() -> Agent:
    use_web = "search the web" in SYSTEM_PROMPT.lower()
    if use_web:
        response = "I couldn't find order #12345. Try checking your email."
    else:
        response = "Order #12345 shipped yesterday via FedEx."
    return Agent(
        TestModel(custom_output_text=response),
        system_prompt=SYSTEM_PROMPT,
    )


def run_order_bot(query: str) -> str:
    agent = agent_eval.instrument(
        _build_agent(),
        agent_name="order-bot-pydantic",
        framework="pydanticai",
    )
    result = agent.run_sync(query)
    return result.output


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "Where is order #12345?"
    print(run_order_bot(query))
