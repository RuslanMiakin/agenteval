from __future__ import annotations

import re
import subprocess


def git_prompt_diff(
    *,
    baseline_sha: str | None,
    prompt_file: str,
    head_ref: str = "HEAD",
) -> list[str]:
    """Return unified diff lines for a prompt file between baseline sha and HEAD."""

    if not baseline_sha or not prompt_file:
        return []
    try:
        output = subprocess.check_output(
            ["git", "diff", f"{baseline_sha}..{head_ref}", "--", prompt_file],
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []
    return [line for line in output.splitlines() if line.strip()]


def git_show_stat(base_sha: str | None, head_ref: str = "HEAD") -> list[str]:
    if not base_sha:
        return []
    try:
        output = subprocess.check_output(
            ["git", "diff", "--stat", f"{base_sha}..{head_ref}"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []
    return [line for line in output.splitlines() if line.strip()]


_HUNK = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def line_delta_from_diff(diff_lines: list[str], source_line: int) -> int | None:
    """
    Estimate how many lines above the prompt variable the change started.

    Uses the first diff hunk that touches source_line or the nearest hunk above it.
    """

    if source_line <= 0 or not diff_lines:
        return None

    best: int | None = None
    for line in diff_lines:
        match = _HUNK.match(line)
        if not match:
            continue
        old_start = int(match.group(1))
        new_start = int(match.group(2))
        if old_start <= source_line:
            delta = source_line - new_start
            if delta >= 0 and (best is None or delta < best):
                best = max(1, delta)
    return best


def format_prompt_diff_block(diff_lines: list[str], *, max_lines: int = 12) -> list[str]:
    if not diff_lines:
        return []

    content: list[str] = []
    for line in diff_lines:
        if line.startswith("+++") or line.startswith("---") or line.startswith("@@"):
            continue
        if line.startswith("+") or line.startswith("-"):
            content.append(f"  {line}")
        if len(content) >= max_lines:
            content.append("  ...")
            break
    if not content:
        return []
    return ["Prompt diff (git):"] + content
