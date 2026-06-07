from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agent_eval.baseline.schema import Baseline, BaselineCase
from agent_eval.blame.root_cause import resolve_root_cause, signatures_match, unified_output_diff
from agent_eval.fingerprint.v2 import render_path
from agent_eval.rag.structural import diff_rag_metrics


@dataclass
class BaselineDiffResult:
    left_label: str
    right_label: str
    left_path: str
    right_path: str
    path_changed: bool
    signature_changed: bool
    output_changed: bool
    manifest_changed: bool
    score_changes: dict[str, tuple[float, float]] = field(default_factory=dict)
    rag_diff: dict[str, tuple[Any, Any]] = field(default_factory=dict)
    output_diff_lines: list[str] = field(default_factory=list)
    mode: str = "agent"

    @property
    def changed(self) -> bool:
        return (
            self.path_changed
            or self.signature_changed
            or self.output_changed
            or self.manifest_changed
            or bool(self.score_changes)
            or bool(self.rag_diff)
        )


def compare_baselines(
    left: Baseline,
    right: Baseline,
    *,
    left_label: str,
    right_label: str,
) -> BaselineDiffResult:
    left_case = _select_case(left)
    right_case = _select_case(right)
    left_fp = left_case.fingerprint
    right_fp = right_case.fingerprint
    mode = left.mode or right.mode or "agent"

    path_changed = left_fp.tool_sequence != right_fp.tool_sequence
    signature_changed = not signatures_match(left_fp, right_fp)
    output_changed = left_case.output_text != right_case.output_text

    root = resolve_root_cause(left.manifest, right.manifest)
    manifest_changed = root.primary != "non_deterministic_drift"

    score_changes: dict[str, tuple[float, float]] = {}
    for name, old in left_case.scores.items():
        new = right_case.scores.get(name)
        if new is not None and old != new:
            score_changes[name] = (old, new)

    rag_diff: dict[str, tuple[Any, Any]] = {}
    if mode == "rag" and left_fp.rag and right_fp.rag:
        rag_diff = diff_rag_metrics(left_fp.rag, right_fp.rag)

    diff_lines: list[str] = []
    if output_changed:
        diff_lines = unified_output_diff(left_case.output_text, right_case.output_text)

    return BaselineDiffResult(
        left_label=left_label,
        right_label=right_label,
        left_path=render_path(left_fp.tool_sequence),
        right_path=render_path(right_fp.tool_sequence),
        path_changed=path_changed,
        signature_changed=signature_changed,
        output_changed=output_changed,
        manifest_changed=manifest_changed,
        score_changes=score_changes,
        rag_diff=rag_diff,
        output_diff_lines=diff_lines,
        mode=mode,
    )


def format_baseline_diff(result: BaselineDiffResult, *, verbose: bool = False) -> str:
    if not result.changed:
        return f"No behavior change between {result.left_label} and {result.right_label}."

    lines = [
        f"Baseline diff: {result.left_label} -> {result.right_label}",
        "",
        f"{result.left_label}:",
        f"  {result.left_path}",
        "",
        f"{result.right_label}:",
        f"  {result.right_path}",
        "",
    ]

    if result.rag_diff:
        lines.append("Retrieval metrics:")
        for key, (old, new) in result.rag_diff.items():
            lines.append(f"  {key}: {old} -> {new}")
        lines.append("")

    if result.score_changes:
        lines.append("Scores:")
        for name, (old, new) in result.score_changes.items():
            lines.append(f"  {name}: {old} -> {new}")
        lines.append("")

    if result.path_changed:
        lines.append("Behavior path changed.")
    if result.signature_changed:
        lines.append("Behavior signature changed.")
    if result.manifest_changed:
        lines.append("Manifest changed (prompt, model, or RAG config).")

    if verbose and result.output_diff_lines:
        lines.append("")
        lines.append("Output:")
        for diff_line in result.output_diff_lines:
            if diff_line.startswith(("+++", "---", "@@")):
                continue
            if diff_line.startswith("+"):
                lines.append(f"  +{diff_line[1:]}")
            elif diff_line.startswith("-"):
                lines.append(f"  -{diff_line[1:]}")

    return "\n".join(lines)


def _select_case(baseline: Baseline) -> BaselineCase:
    if not baseline.cases:
        raise ValueError(f"Baseline for '{baseline.agent_name}' has no cases")
    return baseline.cases[0]
