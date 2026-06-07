# CI integration

Commit `.agent-eval/baseline.json` (and `baselines/v*.json`) to your repo.

## GitHub Actions

```yaml
- uses: actions/checkout@v4
- uses: actions/setup-python@v5
  with:
    python-version: "3.11"
- run: pip install agent-eval
- run: python examples/order_bot/run.py
- run: agent-eval check --agent order-bot --baseline .agent-eval/baseline.json
- run: agent-eval run-tests tests/agents/*.yaml --baseline .agent-eval/baseline.json
```

## PR comments (JSON)

```bash
agent-eval explain --agent order-bot --json > explain.json
```

Use `verdict`, `root_cause.blame`, and `behavior` fields in PR bots.

## Branch baselines

```bash
agent-eval baseline create --agent order-bot --branch feature/my-pr
agent-eval check --agent order-bot --branch feature/my-pr
```

## Config

`.agent-eval/config.toml`:

```toml
[check]
score_drift_threshold = 0.05
```
