from __future__ import annotations

from agent_eval.baseline.create import get_baseline
from agent_eval.check.verdict import run_check, run_explain
from agent_eval.core.models import Run
from agent_eval.fingerprint.v2 import render_path
from agent_eval.storage.base import StorageBackend


def render_run_summary(run: Run, steps: list) -> str:
    path = render_path([s.name for s in steps if s.type.value in {"llm", "tool_call", "retrieval"}])
    lines = [
        f"Run {run.id[:8]}...",
        f"  Agent:    {run.agent_name}",
        f"  Status:   {run.status.value}",
        f"  Duration: {run.duration_ms}ms",
        f"  Path:     {path}",
        f"  Output:   {run.output!r}",
    ]
    return "\n".join(lines)


def interactive_view(storage: StorageBackend, *, agent: str | None = None) -> None:
    runs = storage.list_runs(agent_name=agent, limit=20)
    if not runs:
        print("No runs found.")
        return

    print("\nRecent runs")
    print("-" * 60)
    for idx, run in enumerate(runs, start=1):
        row = (
            f"  [{idx}] {run.id[:8]}...  {run.agent_name:<14} "
            f"{run.status.value:<6} {run.duration_ms}ms"
        )
        print(row)

    while True:
        print("\nCommands: [number]=show  c=check vs baseline  e=explain  q=quit")
        choice = input("> ").strip().lower()
        if choice in {"q", "quit", "exit"}:
            return
        if choice in {"c", "check"}:
            try:
                run_check(agent_name=agent, emit=True)
            except FileNotFoundError:
                print("No baseline found. Run: agent-eval baseline create --agent <name>")
            except Exception as exc:
                print(f"Check failed: {exc}")
            continue
        if choice in {"e", "explain"}:
            try:
                run_explain(agent_name=agent, emit=True)
            except FileNotFoundError:
                print("No baseline found.")
            except Exception as exc:
                print(f"Explain failed: {exc}")
            continue
        if choice.isdigit():
            index = int(choice) - 1
            if 0 <= index < len(runs):
                run = runs[index]
                steps = storage.get_steps(run.id)
                scores = storage.get_scores(run.id)
                print()
                print(render_run_summary(run, steps))
                print("\nSteps:")
                for step in steps:
                    line = (
                        f"  {step.step_index}. {step.name} "
                        f"({step.type.value}) {step.latency_ms}ms"
                    )
                    print(line)
                if scores:
                    print("\nScores:")
                    for score in scores:
                        print(f"  {score.evaluator}: {score.metrics}")
                try:
                    baseline = get_baseline()
                    if baseline.agent_name == run.agent_name:
                        from agent_eval.diff.engine import compare_run_to_baseline

                        comparison = compare_run_to_baseline(baseline, run, steps, scores)
                        print("\nVs baseline:")
                        print(f"  Expected: {comparison.expected_path}")
                        print(f"  Actual:   {comparison.actual_path}")
                        print(f"  Verdict:  {comparison.verdict}")
                except FileNotFoundError:
                    pass
            else:
                print("Invalid run number.")
            continue
        print("Unknown command.")
