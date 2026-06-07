from __future__ import annotations

from typing import Any

from agent_eval.baseline.schema import Baseline
from agent_eval.core.models import Run, RunManifest
from agent_eval.diff.engine import ComparisonResult


def build_explain_payload(
    comparison: ComparisonResult,
    *,
    baseline: Baseline,
    run: Run,
    include_output_diff: bool = True,
) -> dict[str, Any]:
    baseline_fp = comparison.baseline_case.fingerprint if comparison.baseline_case else None
    current_fp = comparison.current_fingerprint

    payload: dict[str, Any] = {
        "verdict": comparison.verdict.lower(),
        "broken": comparison.broken,
        "warned": comparison.warned,
        "summary": _summary(comparison),
        "agent_name": run.agent_name,
        "run_id": run.id,
        "baseline_source_run_id": baseline.source_run_id,
        "behavior": {
            "baseline_path": _path_list(comparison.expected_path),
            "current_path": _path_list(comparison.actual_path),
            "path_changed": comparison.path_changed,
            "signature_changed": comparison.signature_changed,
            "error_drift": comparison.error_drift,
            "new_error_patterns": comparison.new_error_patterns,
        },
        "root_cause": _root_cause_block(comparison, baseline.manifest, run.manifest),
        "impact": _impact_block(comparison.impact),
        "report_text": None,
    }

    if include_output_diff:
        payload["output_diff"] = {
            "changed": comparison.output_changed,
            "unified_diff": "\n".join(comparison.output_diff_lines),
        }

    if baseline_fp and current_fp:
        payload["fingerprint_v2_delta"] = _fingerprint_delta(baseline_fp, current_fp)
        base_errors = set(baseline_fp.error_patterns)
        curr_errors = set(current_fp.error_patterns)
        added = sorted(curr_errors - base_errors)
        if added:
            payload["fingerprint_v2_delta"]["error_patterns"] = {
                "added": added,
                "removed": sorted(base_errors - curr_errors),
            }

    if comparison.rag_mode and comparison.rag_diff:
        payload["rag_diff"] = {
            key: {"baseline": old, "current": new}
            for key, (old, new) in comparison.rag_diff.items()
        }

    return payload


def _summary(comparison: ComparisonResult) -> str:
    if comparison.verdict == "OK":
        return "Agent behavior matches baseline."
    if comparison.verdict == "WARN":
        pct = int(comparison.impact.get("tool_efficiency_pct", 0))
        return f"Tool efficiency degraded ({pct:+d}%) with unchanged behavior path."
    if comparison.error_drift:
        preview = comparison.new_error_patterns[0] if comparison.new_error_patterns else "error"
        return f"New error pattern detected: {preview}"
    if comparison.path_changed:
        return (
            f"Behavior path changed: {comparison.expected_path} -> {comparison.actual_path}"
        )
    if comparison.output_changed:
        return "Output changed with same behavior path."
    return comparison.root_cause.message


def _path_list(rendered: str) -> list[str]:
    if not rendered:
        return []
    return [part.strip() for part in rendered.split("->")]


def _root_cause_block(
    comparison: ComparisonResult,
    baseline_manifest: RunManifest,
    current_manifest: RunManifest,
) -> dict[str, Any]:
    rc = comparison.root_cause
    blame: dict[str, Any] | None = None
    if rc.blame_file:
        blame = {
            "file": rc.blame_file,
            "line": rc.blame_line,
            "snippet": rc.blame_snippet,
        }

    evidence: dict[str, Any] = {}
    if baseline_manifest.prompt_hash or current_manifest.prompt_hash:
        evidence["prompt_hash"] = {
            "baseline": baseline_manifest.prompt_hash,
            "current": current_manifest.prompt_hash,
            "changed": baseline_manifest.prompt_hash != current_manifest.prompt_hash,
        }
    if baseline_manifest.git or current_manifest.git:
        evidence["git"] = {
            "baseline": baseline_manifest.git,
            "current": current_manifest.git,
            "changed": baseline_manifest.git != current_manifest.git,
        }
    if baseline_manifest.model or current_manifest.model:
        evidence["model"] = {
            "baseline": baseline_manifest.model,
            "current": current_manifest.model,
            "changed": baseline_manifest.model != current_manifest.model,
        }
    if baseline_manifest.rag_config or current_manifest.rag_config:
        evidence["rag_config"] = {
            "baseline": baseline_manifest.rag_config,
            "current": current_manifest.rag_config,
            "changed": baseline_manifest.rag_config != current_manifest.rag_config,
        }

    block: dict[str, Any] = {
        "primary": rc.primary,
        "message": rc.message,
        "blame": blame,
        "evidence": evidence,
    }
    if rc.prompt_diff_lines:
        block["prompt_diff"] = rc.prompt_diff_lines
    if rc.evidence_lines:
        block["git_stat"] = rc.evidence_lines
    return block


def _impact_block(impact: dict[str, str | float]) -> dict[str, Any]:
    result: dict[str, Any] = dict(impact)
    if "quality_baseline" in impact and "quality_current" in impact:
        result["quality_score"] = {
            "baseline": impact["quality_baseline"],
            "current": impact["quality_current"],
        }
        result.pop("quality_baseline", None)
        result.pop("quality_current", None)
    if "retrieval_delta" in impact:
        result["retrieval_reliance_delta"] = impact["retrieval_delta"]
    return result


def _fingerprint_delta(baseline_fp: Any, current_fp: Any) -> dict[str, Any]:
    base_tools = set(baseline_fp.tool_sequence)
    curr_tools = set(current_fp.tool_sequence)
    delta: dict[str, Any] = {
        "tool_sequence": {
            "added": sorted(curr_tools - base_tools),
            "removed": sorted(base_tools - curr_tools),
        },
        "retrieval_count": {
            "baseline": baseline_fp.retrieval_count,
            "current": current_fp.retrieval_count,
        },
        "reasoning_steps_delta": (
            current_fp.reasoning_steps_count - baseline_fp.reasoning_steps_count
        ),
    }
    freq_delta: dict[str, dict[str, int]] = {}
    for tool in sorted(base_tools | curr_tools):
        old = baseline_fp.tool_frequency.get(tool, 0)
        new = current_fp.tool_frequency.get(tool, 0)
        if old != new:
            freq_delta[tool] = {"baseline": old, "current": new}
    if freq_delta:
        delta["tool_frequency"] = freq_delta
    if baseline_fp.behavior_signature != current_fp.behavior_signature:
        delta["behavior_signature"] = {
            "baseline": baseline_fp.behavior_signature,
            "current": current_fp.behavior_signature,
        }
    return delta
