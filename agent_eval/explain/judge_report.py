from __future__ import annotations

from agent_eval.judge.llm_judge import JudgeResult


def format_judge_block(result: JudgeResult) -> str:
    lines = [
        "Judge review (informational):",
        f"  Model               {result.model}",
        f"  Score               {result.score:g}/10",
        f"  Summary             {result.summary}",
    ]
    for issue in result.issues[:5]:
        lines.append(f"  Issue               {issue}")
    lines.append("  (does not affect exit code)")
    return "\n".join(lines)


def append_judge_report(report: str, judge: JudgeResult) -> str:
    block = format_judge_block(judge)
    if not report.strip():
        return block
    return f"{report.rstrip()}\n\n{block}"
