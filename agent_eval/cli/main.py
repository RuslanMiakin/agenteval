from __future__ import annotations

import json
from pathlib import Path

import typer

from agent_eval.baseline.create import create_baseline
from agent_eval.baseline.diff import compare_baselines, format_baseline_diff
from agent_eval.baseline.history import format_history
from agent_eval.baseline.promote import promote_baseline
from agent_eval.baseline.versions import list_history
from agent_eval.check.verdict import run_check, run_explain
from agent_eval.config import ensure_agent_eval_dir, resolve_baseline_path, resolve_db_path
from agent_eval.runner.run_tests import run_suites
from agent_eval.storage.sqlite import SQLiteBackend

app = typer.Typer(
    name="agent-eval",
    help="Behavioral regression testing for AI agents.",
    no_args_is_help=True,
    add_completion=False,
)

baseline_app = typer.Typer(help="Manage behavior baselines.")
app.add_typer(baseline_app, name="baseline")


@app.command("init")
def init_cmd() -> None:
    """Create .agent-eval/ directory and default config."""
    from agent_eval.settings import ensure_config_file

    path = ensure_agent_eval_dir()
    config = ensure_config_file()
    typer.echo(f"Initialized {path}/")
    typer.echo(f"Config: {config}")


@baseline_app.command("create")
def baseline_create(
    agent: str = typer.Option(..., "--agent", help="Agent name."),
    from_run: str | None = typer.Option(None, "--from-run", help="Run ID to snapshot."),
    mode: str = typer.Option("agent", "--mode", help="Baseline mode: agent or rag."),
    tag: str | None = typer.Option(None, "--tag", help="Version tag (e.g. v2)."),
    output: str | None = typer.Option(None, "-o", "--output", help="Baseline output path."),
    branch: str | None = typer.Option(None, "--branch", help="Git branch for baseline storage."),
    with_quality_metrics: bool = typer.Option(
        False,
        "--with-quality-metrics",
        help="Attach optional Ragas quality metrics (requires agent-eval[rag]).",
    ),
) -> None:
    """Snapshot known-good agent behavior."""
    storage = SQLiteBackend(resolve_db_path())
    out = resolve_baseline_path(
        Path(output) if output else None,
        branch=branch,
        auto_branch=branch is not None,
    )
    baseline = create_baseline(
        agent_name=agent,
        storage=storage,
        from_run_id=from_run,
        mode=mode,
        output_path=Path(output) if output else None,
        tag=tag,
        with_quality_metrics=with_quality_metrics,
        branch=branch,
    )
    target = out if output else str(out)
    typer.echo(f"Baseline created for {baseline.agent_name} -> {target}")


@baseline_app.command("history")
def baseline_history(
    agent: str | None = typer.Option(None, "--agent", help="Filter by agent name."),
    branch: str | None = typer.Option(None, "--branch", help="Git branch baseline scope."),
) -> None:
    """List behavior baseline versions."""
    entries = list_history(agent_name=agent, branch=branch, auto_branch=branch is not None)
    typer.echo(format_history(entries))


@baseline_app.command("promote")
def baseline_promote(
    target: str = typer.Argument(..., help="Version (v2) or run ID to promote."),
    agent: str | None = typer.Option(None, "--agent", help="Agent name."),
    branch: str | None = typer.Option(None, "--branch", help="Git branch baseline scope."),
) -> None:
    """Promote a baseline version to active."""
    storage = SQLiteBackend(resolve_db_path())
    result = promote_baseline(
        target,
        storage=storage,
        agent_name=agent,
        branch=branch,
    )
    baseline = result.baseline
    typer.echo(f"Promoted {target} -> active baseline for {baseline.agent_name}")
    if result.diff_report:
        typer.echo("")
        typer.echo(result.diff_report)


@baseline_app.command("diff")
def baseline_diff_cmd(
    left: str = typer.Argument(..., help="Left baseline version (e.g. v1)."),
    right: str = typer.Argument(..., help="Right baseline version (e.g. v2)."),
    agent: str | None = typer.Option(None, "--agent", help="Agent name filter."),
    branch: str | None = typer.Option(None, "--branch", help="Git branch baseline scope."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Include output diff."),
) -> None:
    """Compare two baseline versions."""
    from agent_eval.baseline.versions import load_version

    try:
        left_base = load_version(left, branch=branch, auto_branch=branch is not None)
        right_base = load_version(right, branch=branch, auto_branch=branch is not None)
    except FileNotFoundError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc

    if agent and left_base.agent_name != agent:
        typer.echo(f"Version {left} belongs to '{left_base.agent_name}', not '{agent}'", err=True)
        raise typer.Exit(1)
    if agent and right_base.agent_name != agent:
        typer.echo(f"Version {right} belongs to '{right_base.agent_name}', not '{agent}'", err=True)
        raise typer.Exit(1)

    diff = compare_baselines(left_base, right_base, left_label=left, right_label=right)
    typer.echo(format_baseline_diff(diff, verbose=verbose))
    if diff.changed:
        raise typer.Exit(1)


@app.command("check")
def check_cmd(
    agent: str | None = typer.Option(None, "--agent", help="Agent name."),
    baseline: str | None = typer.Option(None, "--baseline", help="Baseline JSON path."),
    branch: str | None = typer.Option(None, "--branch", help="Git branch baseline scope."),
    as_json: bool = typer.Option(False, "--json", help="Output structured JSON."),
    with_judge: bool = typer.Option(
        False,
        "--with-judge",
        help="Run optional LLM judge review (requires [judge] config and agent-eval[judge]).",
    ),
) -> None:
    """Did you break your agent?"""
    from agent_eval.judge.llm_judge import JudgeError

    try:
        result = run_check(
            agent_name=agent,
            baseline_path=Path(baseline) if baseline else None,
            branch=branch,
            auto_branch=baseline is None,
            as_json=as_json,
            with_judge=with_judge,
        )
    except JudgeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    raise typer.Exit(result.exit_code)


@app.command("explain")
def explain_cmd(
    agent: str | None = typer.Option(None, "--agent", help="Agent name."),
    baseline: str | None = typer.Option(None, "--baseline", help="Baseline JSON path."),
    run: str | None = typer.Option(None, "--run", help="Run ID to explain."),
    branch: str | None = typer.Option(None, "--branch", help="Git branch baseline scope."),
    as_json: bool = typer.Option(False, "--json", help="Output structured JSON."),
    with_judge: bool = typer.Option(
        False,
        "--with-judge",
        help="Run optional LLM judge review (requires [judge] config and agent-eval[judge]).",
    ),
) -> None:
    """Explain what changed and why."""
    from agent_eval.judge.llm_judge import JudgeError

    try:
        result = run_explain(
            agent_name=agent,
            run_id=run,
            baseline_path=Path(baseline) if baseline else None,
            branch=branch,
            auto_branch=baseline is None,
            as_json=as_json,
            with_judge=with_judge,
        )
    except JudgeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    raise typer.Exit(result.exit_code)


@app.command("list")
def list_cmd(
    agent: str | None = typer.Option(None, "--agent", help="Filter by agent."),
    limit: int = typer.Option(20, "--limit", help="Max runs to show."),
) -> None:
    """List recent captured runs."""
    storage = SQLiteBackend(resolve_db_path())
    runs = storage.list_runs(agent_name=agent, limit=limit)
    if not runs:
        typer.echo("No runs found.")
        return
    typer.echo(f"{'RUN ID':<38} {'AGENT':<16} {'STATUS':<8} {'DURATION'}")
    for run in runs:
        typer.echo(f"{run.id:<38} {run.agent_name:<16} {run.status.value:<8} {run.duration_ms}ms")


@app.command("show")
def show_cmd(
    run_id: str = typer.Argument(..., help="Run ID."),
    as_json: bool = typer.Option(False, "--json", help="Output JSON."),
) -> None:
    """Show run details."""
    storage = SQLiteBackend(resolve_db_path())
    run = storage.get_run(run_id)
    if run is None:
        typer.echo(f"Run not found: {run_id}", err=True)
        raise typer.Exit(1)
    steps = storage.get_steps(run_id)
    scores = storage.get_scores(run_id)
    if as_json:
        payload = {
            "run": run.to_dict(),
            "steps": [s.to_dict() for s in steps],
            "scores": [s.to_dict() for s in scores],
        }
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    typer.echo(f"Run {run.id}  agent={run.agent_name}  status={run.status.value}")
    typer.echo(f"Input:  {run.input!r}")
    typer.echo(f"Output: {run.output!r}")
    typer.echo("Steps:")
    for step in steps:
        typer.echo(f"  [{step.step_index}] {step.name} ({step.type.value}) {step.latency_ms}ms")


@app.command("export")
def export_cmd(
    run_id: str = typer.Argument(..., help="Run ID."),
    output: str = typer.Option(..., "-o", "--output", help="Output file."),
    fmt: str = typer.Option("json", "--format", help="Export format: json, jsonl, otel."),
) -> None:
    """Export run to JSON, JSONL, or OpenTelemetry JSON."""
    from agent_eval.export.formats import run_to_jsonl, run_to_otel_spans

    storage = SQLiteBackend(resolve_db_path())
    run = storage.get_run(run_id)
    if run is None:
        typer.echo(f"Run not found: {run_id}", err=True)
        raise typer.Exit(1)
    steps = storage.get_steps(run_id)
    scores = storage.get_scores(run_id)

    out_path = Path(output)
    if fmt == "json":
        payload = {
            "run": run.to_dict(),
            "steps": [s.to_dict() for s in steps],
            "scores": [s.to_dict() for s in scores],
        }
        out_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    elif fmt == "jsonl":
        out_path.write_text(run_to_jsonl(run, steps, scores), encoding="utf-8")
    elif fmt == "otel":
        payload = run_to_otel_spans(run, steps)
        out_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    else:
        typer.echo(f"Unknown format: {fmt}. Use json, jsonl, or otel.", err=True)
        raise typer.Exit(1)
    typer.echo(f"Exported {run_id} ({fmt}) -> {output}")


@app.command("view")
def view_cmd(
    agent: str | None = typer.Option(None, "--agent", help="Filter by agent."),
) -> None:
    """Interactive terminal viewer for recent runs."""
    from agent_eval.cli.view import interactive_view

    storage = SQLiteBackend(resolve_db_path())
    interactive_view(storage, agent=agent)


@app.command("serve")
def serve_cmd(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host."),
    port: int = typer.Option(8787, "--port", help="Bind port."),
) -> None:
    """Start read-only HTTP API for runs and baselines."""
    try:
        import uvicorn

        from agent_eval.server.app import create_app
    except ImportError:
        typer.echo("Server requires: pip install agent-eval[server]", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"AgentEval read-only API at http://{host}:{port}")
    typer.echo("Endpoints: /health /runs /baseline /check /explain (?format=json)")
    uvicorn.run(create_app(), host=host, port=port)


@app.command("run-tests")
def run_tests_cmd(
    paths: list[str] = typer.Argument(..., help="Test suite YAML files."),
    baseline: str | None = typer.Option(None, "--baseline", help="Baseline path."),
    branch: str | None = typer.Option(None, "--branch", help="Git branch baseline scope."),
) -> None:
    """Run agent test suites and check against baseline."""
    suite_paths = [Path(p) for p in paths]
    code = run_suites(
        suite_paths,
        baseline=resolve_baseline_path(
            Path(baseline) if baseline else None,
            branch=branch,
            auto_branch=branch is not None or baseline is None,
        ),
    )
    raise typer.Exit(code)


def main() -> None:
    app()


if __name__ == "__main__":
    app()
