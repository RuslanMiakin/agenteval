from __future__ import annotations

from dataclasses import dataclass

from agent_eval.baseline.create import build_and_save_from_run
from agent_eval.baseline.diff import compare_baselines, format_baseline_diff
from agent_eval.baseline.schema import Baseline
from agent_eval.baseline.versions import promote_version
from agent_eval.storage.sqlite import SQLiteBackend


@dataclass
class PromoteResult:
    baseline: Baseline
    diff_report: str | None = None


def promote_baseline(
    target: str,
    *,
    storage: SQLiteBackend,
    agent_name: str | None = None,
    branch: str | None = None,
) -> PromoteResult:
    if target.startswith("v") and target[1:].isdigit():
        baseline, previous = promote_version(
            target,
            agent_name=agent_name,
            branch=branch,
            auto_branch=branch is not None,
        )
        diff_report = None
        if previous is not None:
            diff = compare_baselines(
                previous,
                baseline,
                left_label="previous active",
                right_label=target,
            )
            if diff.changed:
                diff_report = format_baseline_diff(diff, verbose=True)
        return PromoteResult(baseline=baseline, diff_report=diff_report)

    run = storage.get_run(target)
    if run is None:
        raise ValueError(f"Unknown version or run id: {target}")
    if agent_name and run.agent_name != agent_name:
        raise ValueError(f"Run belongs to '{run.agent_name}', expected '{agent_name}'")

    baseline = build_and_save_from_run(run, storage, branch=branch)
    return PromoteResult(baseline=baseline)
