from __future__ import annotations

from agent_eval.diff.engine import ComparisonResult


def format_check_report(result: ComparisonResult, *, verbose: bool = False) -> str:
    if result.verdict == "OK":
        return "OK - agent behavior matches baseline."

    header = "Regression detected." if result.broken else "Behavior warning."
    lines = [header, ""]
    lines.append("Expected:")
    lines.append(f"  {result.expected_path}")
    lines.append("")
    lines.append("Actual:")
    lines.append(f"  {result.actual_path}")
    lines.append("")

    if result.rag_mode and result.rag_diff:
        lines.extend(_format_rag_block(result.rag_diff))
        lines.append("")

    lines.extend(result.root_cause.format_block())
    lines.append("")

    if result.impact or result.new_error_patterns:
        lines.append("Impact:")
        if "tool_efficiency_pct" in result.impact:
            pct = int(result.impact["tool_efficiency_pct"])
            lines.append(f"  Tool efficiency     {pct:+d}%")
        if "quality_baseline" in result.impact and "quality_current" in result.impact:
            base = _display_score(result.impact["quality_baseline"])
            curr = _display_score(result.impact["quality_current"])
            lines.append(f"  Quality score       {base} -> {curr}")
        if result.impact.get("score_drift"):
            lines.append("  Score drift           quality regressed beyond threshold")
        if result.impact.get("quality_soft_drop"):
            drop = float(result.impact["quality_soft_drop"])
            lines.append(f"  Quality soft drop     {drop:+.2f} (below drift threshold)")
        if result.error_drift and result.new_error_patterns:
            for pattern in result.new_error_patterns[:3]:
                lines.append(f"  Error drift           {pattern}")
        if "retrieval_delta" in result.impact:
            delta = int(result.impact["retrieval_delta"])
            if delta != 0:
                lines.append(f"  Retrieval steps     {delta:+d}")
        if "retrieval_coverage_pct" in result.impact:
            pct = int(result.impact["retrieval_coverage_pct"])
            lines.append(f"  Retrieval coverage    {pct:+d}%")
        if "grounding_delta_pct" in result.impact:
            pct = int(result.impact["grounding_delta_pct"])
            lines.append(f"  Grounding             {pct:+d}%")
        if result.warned:
            lines.append("  Efficiency only       path and output unchanged")
        lines.append("")

    if verbose and result.output_diff_lines:
        lines.append("Output:")
        for diff_line in result.output_diff_lines:
            if (
                diff_line.startswith("+++")
                or diff_line.startswith("---")
                or diff_line.startswith("@@")
            ):
                continue
            if diff_line.startswith("+"):
                lines.append(f"  +{diff_line[1:]}")
            elif diff_line.startswith("-"):
                lines.append(f"  -{diff_line[1:]}")
        lines.append("")

    if result.verdict == "WARN":
        lines.append("Verdict: WARN - tool efficiency degraded, behavior path unchanged")
    elif result.broken:
        lines.append("Verdict: FAIL")
    else:
        lines.append(f"Verdict: {result.verdict}")
    return "\n".join(lines)


def _format_rag_block(rag_diff: dict[str, tuple[object, object]]) -> list[str]:
    lines = ["Retrieval changed:"]
    labels = {
        "chunks_retrieved": "chunks retrieved",
        "unique_source_count": "unique sources",
        "context_token_count": "context tokens",
        "citation_count": "citations in output",
        "grounded_span_ratio": "grounded span ratio",
        "empty_retrieval": "empty retrieval",
    }
    for key, (old, new) in rag_diff.items():
        label = labels.get(key, key)
        if key == "grounded_span_ratio":
            old_pct = int(float(old) * 100)
            new_pct = int(float(new) * 100)
            lines.append(f"  {label + ':':<22} {old_pct}% -> {new_pct}%")
        elif key == "empty_retrieval":
            lines.append(f"  {label + ':':<22} {old} -> {new}")
        else:
            lines.append(f"  {label + ':':<22} {old} -> {new}")
    return lines


def _display_score(value: float) -> str:
    if 0 < value <= 1:
        return str(int(round(value * 100)))
    return str(int(round(value)))


def format_explain_report(result: ComparisonResult) -> str:
    return format_check_report(result, verbose=True)
