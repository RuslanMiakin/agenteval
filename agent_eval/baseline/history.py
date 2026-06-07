from __future__ import annotations

from agent_eval.baseline.versions import VersionEntry


def format_history(entries: list[VersionEntry]) -> str:
    if not entries:
        return "No baseline versions found."

    agent = entries[0].baseline.agent_name
    branch_label = f" [{entries[0].branch}]" if entries[0].branch else ""
    lines = [f"Behavior versions — {agent}{branch_label}", "-" * 34]

    for entry in entries:
        fp = entry.baseline.cases[0].fingerprint if entry.baseline.cases else None
        path_str = " -> ".join(fp.tool_sequence) if fp else "(empty)"
        git_sha = (entry.baseline.manifest.git or {}).get("sha", "unknown")
        sig = fp.behavior_signature[:20] + "…" if fp and fp.behavior_signature else "?"
        active = " (active)" if entry.active else ""
        lines.append(
            f"  {entry.version}{active}  {entry.baseline.created_at[:10]}  "
            f"git:{git_sha}  sig:{sig}  {path_str}"
        )

    active_entry = next((e for e in entries if e.active), None)
    if active_entry:
        lines.append("")
        lines.append(f"Active: {active_entry.version}  ({active_entry.path})")
    return "\n".join(lines)
