from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent_eval.baseline.create import get_baseline
from agent_eval.baseline.schema import Baseline
from agent_eval.config import resolve_db_path
from agent_eval.core.models import Run, Step
from agent_eval.diff.engine import ComparisonResult, compare_run_to_baseline
from agent_eval.explain.json_report import build_explain_payload
from agent_eval.explain.judge_report import append_judge_report
from agent_eval.explain.report import format_check_report, format_explain_report
from agent_eval.judge.llm_judge import (
    JudgeError,
    JudgeResult,
    evaluate_run,
    resolve_judge_api_key,
    resolve_judge_model,
)
from agent_eval.settings import load_settings
from agent_eval.storage.sqlite import SQLiteBackend


@dataclass
class CheckResult:
    broken: bool
    report_text: str
    exit_code: int
    comparison: ComparisonResult | None = None
    json_payload: dict[str, Any] = field(default_factory=dict)


def run_check(
    *,
    agent_name: str | None = None,
    run_id: str | None = None,
    baseline_path: Path | None = None,
    db_path: Path | None = None,
    branch: str | None = None,
    auto_branch: bool = True,
    emit: bool = True,
    verbose: bool = False,
    as_json: bool = False,
    with_judge: bool = False,
) -> CheckResult:
    baseline, run, comparison, steps = _load_comparison(
        agent_name=agent_name,
        run_id=run_id,
        baseline_path=baseline_path,
        db_path=db_path,
        branch=branch,
        auto_branch=auto_branch,
    )
    report = format_check_report(comparison, verbose=verbose)
    payload = build_explain_payload(
        comparison,
        baseline=baseline,
        run=run,
        include_output_diff=verbose,
    )
    judge = _maybe_run_judge(run, steps, with_judge=with_judge)
    if judge is not None:
        report = append_judge_report(report, judge)
        payload["judge"] = judge.to_dict()
    payload["report_text"] = report

    if emit:
        if as_json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(report, file=sys.stderr if comparison.broken else sys.stdout)

    return CheckResult(
        broken=comparison.broken,
        report_text=report,
        exit_code=1 if comparison.broken else 0,
        comparison=comparison,
        json_payload=payload,
    )


def run_explain(
    *,
    agent_name: str | None = None,
    run_id: str | None = None,
    baseline_path: Path | None = None,
    db_path: Path | None = None,
    branch: str | None = None,
    auto_branch: bool = True,
    emit: bool = True,
    as_json: bool = False,
    with_judge: bool = False,
) -> CheckResult:
    baseline, run, comparison, steps = _load_comparison(
        agent_name=agent_name,
        run_id=run_id,
        baseline_path=baseline_path,
        db_path=db_path,
        branch=branch,
        auto_branch=auto_branch,
    )
    report = format_explain_report(comparison)
    payload = build_explain_payload(
        comparison,
        baseline=baseline,
        run=run,
        include_output_diff=True,
    )
    judge = _maybe_run_judge(run, steps, with_judge=with_judge)
    if judge is not None:
        report = append_judge_report(report, judge)
        payload["judge"] = judge.to_dict()
    payload["report_text"] = report

    if emit:
        if as_json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(report)

    return CheckResult(
        broken=comparison.broken,
        report_text=report,
        exit_code=1 if comparison.broken else 0,
        comparison=comparison,
        json_payload=payload,
    )


def _load_comparison(
    *,
    agent_name: str | None,
    run_id: str | None,
    baseline_path: Path | None,
    db_path: Path | None,
    branch: str | None,
    auto_branch: bool,
) -> tuple[Baseline, Run, ComparisonResult, list[Step]]:
    baseline = get_baseline(
        baseline_path,
        branch=branch,
        auto_branch=auto_branch if baseline_path is None else False,
    )
    name = agent_name or baseline.agent_name
    storage = SQLiteBackend(resolve_db_path(db_path))

    if run_id:
        run = storage.get_run(run_id)
        if run is None:
            raise ValueError(f"Run not found: {run_id}")
    else:
        runs = storage.list_runs(agent_name=name, limit=1)
        if not runs:
            raise ValueError(f"No runs found for agent '{name}'.")
        run = runs[0]

    steps = storage.get_steps(run.id)
    scores = storage.get_scores(run.id)
    comparison = compare_run_to_baseline(baseline, run, steps, scores)
    return baseline, run, comparison, steps


def _maybe_run_judge(run: Run, steps: list[Step], *, with_judge: bool) -> JudgeResult | None:
    if not with_judge:
        return None

    settings = load_settings()
    model = resolve_judge_model(config_model=settings.judge_model)
    if not model:
        raise JudgeError(
            "Judge enabled but no model configured. "
            "Set [judge] model in .agent-eval/config.toml or AGENT_EVAL_JUDGE_MODEL."
        )

    api_key = resolve_judge_api_key(config_api_key=settings.judge_api_key)
    if not api_key:
        raise JudgeError(
            "Judge enabled but no API key found. "
            "Set [judge] api_key in config or AGENT_EVAL_JUDGE_API_KEY / OPENAI_API_KEY."
        )

    return evaluate_run(
        run,
        steps,
        model=model,
        api_key=api_key,
        base_url=settings.judge_base_url,
    )
