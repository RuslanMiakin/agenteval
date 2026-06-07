# AgentEval

**Git blame for AI agent behavior.**

One command after every code change:

```bash
agent-eval check --agent order-bot
```

## Install

```bash
pip install agent-eval
# or from source
pip install -e ".[dev]"
```

## 20-second demo

```bash
python examples/order_bot/run.py
agent-eval baseline create --agent order-bot
# edit SYSTEM_PROMPT in examples/order_bot/run.py
python examples/order_bot/run.py
agent-eval check --agent order-bot
```

See [Quick start](quickstart.md) for integration options.
