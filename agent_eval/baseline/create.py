from __future__ import annotations

from pathlib import Path

from agent_eval.baseline.schema import Baseline, build_baseline_from_run, save_baseline
from agent_eval.baseline.versions import load_active_baseline, save_versioned_baseline
from agent_eval.config import resolve_baseline_path
from agent_eval.core.models import Run, utc_now_iso
from agent_eval.storage.sqlite import SQLiteBackend


def build_and_save_from_run(
    run: Run,
    storage: SQLiteBackend,
    *,
    mode: str = "agent",
    case_name: str = "default",
    output_path: Path | None = None,
    version: str | None = None,
    use_versioning: bool = True,
    with_quality_metrics: bool = False,
    branch: str | None = None,
) -> Baseline:
    steps = storage.get_steps(run.id)
    scores = storage.get_scores(run.id)
    baseline = build_baseline_from_run(run, steps, scores, mode=mode, case_name=case_name)
    baseline.created_at = utc_now_iso()

    if with_quality_metrics and mode == "rag":
        from agent_eval.rag.ragas_bridge import attach_quality_metrics_to_run

        try:
            quality = attach_quality_metrics_to_run(run, steps)
            if baseline.cases:
                baseline.cases[0].scores.update(quality)
        except ImportError as exc:
            raise ImportError(
                "Ragas metrics require: pip install agent-eval[rag]"
            ) from exc

    if use_versioning and output_path is None:
        save_versioned_baseline(
            baseline,
            version=version,
            branch=branch,
            auto_branch=branch is not None,
        )
        return baseline

    out = resolve_baseline_path(output_path, branch=branch, auto_branch=branch is not None)
    save_baseline(baseline, out)
    return baseline


def create_baseline(
    *,
    agent_name: str,
    storage: SQLiteBackend,
    from_run_id: str | None = None,
    mode: str = "agent",
    output_path: Path | None = None,
    tag: str | None = None,
    with_quality_metrics: bool = False,
    branch: str | None = None,
) -> Baseline:
    if from_run_id:
        run = storage.get_run(from_run_id)
        if run is None:
            raise ValueError(f"Run not found: {from_run_id}")
        if run.agent_name != agent_name:
            raise ValueError(
                f"Run {from_run_id} belongs to agent '{run.agent_name}', expected '{agent_name}'"
            )
    else:
        runs = storage.list_runs(agent_name=agent_name, limit=1)
        if not runs:
            raise ValueError(
                f"No runs found for agent '{agent_name}'. "
                "Run your agent first, then create a baseline."
            )
        run = runs[0]

    version = tag if tag and tag.startswith("v") else None
    if tag and not tag.startswith("v"):
        version = tag

    return build_and_save_from_run(
        run,
        storage,
        mode=mode,
        output_path=output_path,
        version=version,
        use_versioning=output_path is None,
        with_quality_metrics=with_quality_metrics,
        branch=branch,
    )


def get_baseline(
    path: Path | None = None,
    *,
    branch: str | None = None,
    auto_branch: bool = True,
) -> Baseline:
    baseline_path = resolve_baseline_path(
        path,
        branch=branch,
        auto_branch=auto_branch if path is None else False,
    )
    if not baseline_path.exists():
        raise FileNotFoundError(
            f"No baseline at {baseline_path}. Run: agent-eval baseline create --agent <name>"
        )
    try:
        return load_active_baseline(
            baseline_path,
            branch=branch,
            auto_branch=auto_branch if path is None else False,
        )
    except FileNotFoundError:
        from agent_eval.baseline.schema import load_baseline

        return load_baseline(baseline_path)
