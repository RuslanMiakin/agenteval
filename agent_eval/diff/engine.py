from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agent_eval.baseline.schema import Baseline, BaselineCase
from agent_eval.blame.root_cause import (
    RootCause,
    resolve_root_cause,
    signatures_match,
    unified_output_diff,
)
from agent_eval.check.regression import detect_error_drift, efficiency_degraded
from agent_eval.check.score_drift import score_regressed
from agent_eval.core.models import Run, Score, Step, canonical_output_text
from agent_eval.fingerprint.v2 import (
    Fingerprint,
    extract_fingerprint,
    output_changed,
    render_path,
)
from agent_eval.rag.structural import diff_rag_metrics, rag_regression


@dataclass
class ComparisonResult:
    broken: bool
    expected_path: str
    actual_path: str
    path_changed: bool
    output_changed: bool
    signature_changed: bool
    root_cause: RootCause
    impact: dict[str, str | float] = field(default_factory=dict)
    output_diff_lines: list[str] = field(default_factory=list)
    baseline_case: BaselineCase | None = None
    current_fingerprint: Fingerprint | None = None
    rag_diff: dict[str, tuple[Any, Any]] = field(default_factory=dict)
    rag_mode: bool = False
    error_drift: bool = False
    new_error_patterns: list[str] = field(default_factory=list)
    warned: bool = False

    @property
    def verdict(self) -> str:
        if self.broken:
            return "FAIL"
        if self.warned:
            return "WARN"
        return "OK"


def compare_run_to_baseline(
    baseline: Baseline,
    run: Run,
    steps: list[Step],
    scores: list[Score],
) -> ComparisonResult:
    case = _select_case(baseline)
    mode = baseline.mode or "agent"
    current_fp = extract_fingerprint(steps, run, mode=mode)
    current_output = canonical_output_text(run.output)
    baseline_fp = case.fingerprint

    path_diff = baseline_fp.tool_sequence != current_fp.tool_sequence
    sig_diff = not signatures_match(baseline_fp, current_fp)
    out_diff = output_changed(case.output_text, current_output)

    rag_diff: dict[str, tuple[Any, Any]] = {}
    rag_broken = False
    if mode == "rag" and baseline_fp.rag and current_fp.rag:
        rag_diff = diff_rag_metrics(baseline_fp.rag, current_fp.rag)
        rag_broken = rag_regression(baseline_fp.rag, current_fp.rag)

    impact = _compute_impact(baseline_fp, current_fp, case.scores, scores, rag_diff)
    score_drift = bool(impact.get("score_drift"))
    error_drift, new_errors = detect_error_drift(baseline_fp, current_fp, run)
    if error_drift:
        impact["error_drift"] = 1.0

    hard_fail = path_diff or sig_diff or out_diff or rag_broken or score_drift or error_drift
    warned = not hard_fail and efficiency_degraded(impact)
    broken = hard_fail

    root_cause = resolve_root_cause(baseline.manifest, run.manifest)
    if error_drift and broken:
        preview = new_errors[0] if new_errors else "agent run failed"
        root_cause = RootCause(
            primary="error_drift",
            message=f"New error pattern detected: {preview}",
        )

    diff_lines: list[str] = []
    if out_diff:
        diff_lines = unified_output_diff(case.output_text, current_output)

    return ComparisonResult(
        broken=broken,
        expected_path=render_path(baseline_fp.tool_sequence),
        actual_path=render_path(current_fp.tool_sequence),
        path_changed=path_diff,
        output_changed=out_diff,
        signature_changed=sig_diff,
        root_cause=root_cause,
        impact=impact,
        output_diff_lines=diff_lines,
        baseline_case=case,
        current_fingerprint=current_fp,
        rag_diff=rag_diff,
        rag_mode=mode == "rag",
        error_drift=error_drift,
        new_error_patterns=new_errors,
        warned=warned,
    )


def _select_case(baseline: Baseline) -> BaselineCase:
    if not baseline.cases:
        raise ValueError("Baseline has no cases")
    return baseline.cases[0]


def _compute_impact(
    baseline_fp: Fingerprint,
    current_fp: Fingerprint,
    baseline_scores: dict[str, float],
    scores: list[Score],
    rag_diff: dict[str, tuple[Any, Any]] | None = None,
) -> dict[str, str | float]:
    impact: dict[str, str | float] = {}

    base_tools = max(1, len(baseline_fp.tool_sequence))
    curr_tools = max(1, len(current_fp.tool_sequence))
    efficiency = round((base_tools / curr_tools - 1.0) * 100)
    if efficiency != 0:
        impact["tool_efficiency_pct"] = float(efficiency)

    current_scores = {}
    for score in scores:
        if score.evaluator.startswith("metric:"):
            name = score.evaluator.removeprefix("metric:")
            value = score.metrics.get("score")
            if isinstance(value, (int, float)):
                current_scores[name] = float(value)

    if "quality" in baseline_scores and "quality" in current_scores:
        impact["quality_baseline"] = baseline_scores["quality"]
        impact["quality_current"] = current_scores["quality"]
        if score_regressed(baseline_scores["quality"], current_scores["quality"]):
            impact["score_drift"] = 1.0
        elif current_scores["quality"] < baseline_scores["quality"]:
            impact["quality_soft_drop"] = float(
                current_scores["quality"] - baseline_scores["quality"]
            )

    if baseline_fp.retrieval_count != current_fp.retrieval_count:
        delta = current_fp.retrieval_count - baseline_fp.retrieval_count
        impact["retrieval_delta"] = float(delta)

    if rag_diff:
        if "chunks_retrieved" in rag_diff:
            old, new = rag_diff["chunks_retrieved"]
            if old:
                impact["retrieval_coverage_pct"] = round((new / old - 1.0) * 100)
        if "grounded_span_ratio" in rag_diff:
            old, new = rag_diff["grounded_span_ratio"]
            impact["grounding_delta_pct"] = round((new - old) * 100)

    return impact
