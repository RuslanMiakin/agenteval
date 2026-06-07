# Quick start

## Manual tracing

```python
from agent_eval.core.trace import Trace

with Trace(agent_name="order-bot") as tr:
    tr.set_prompt(SYSTEM_PROMPT)
    tr.step("retrieve", type="retrieval", output=docs)
    tr.step("search_orders", type="tool_call", output=order)
    tr.step("answer", type="llm", output=answer)
    tr._output = answer
```

## Runtime integrations

```python
import agent_eval

bot = agent_eval.instrument(bot, agent_name="order-bot", framework="pydanticai")
graph = agent_eval.instrument(graph, agent_name="research", framework="langgraph")
```

Extras: `[pydanticai]`, `[langgraph]`, `[openai]`, `[crewai]`, `[langchain]`, `[integrations]`.

## Baseline workflow

```bash
agent-eval init
agent-eval baseline create --agent order-bot
agent-eval check --agent order-bot
agent-eval explain --agent order-bot
agent-eval baseline history
agent-eval baseline diff v1 v2
```

## JSON for automation

```bash
agent-eval explain --agent order-bot --json
```

Structured fields: `verdict`, `behavior`, `root_cause`, `impact`, `fingerprint_v2_delta`, `output_diff`.
