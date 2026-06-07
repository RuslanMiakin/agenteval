from __future__ import annotations

import difflib
import os
from dataclasses import dataclass, field

from agent_eval.blame.git_diff import (
    format_prompt_diff_block,
    git_prompt_diff,
    git_show_stat,
    line_delta_from_diff,
)
from agent_eval.core.models import PromptSource, RunManifest, canonical_output_text
from agent_eval.fingerprint.v2 import Fingerprint


@dataclass
class RootCause:
    primary: str
    message: str
    blame_file: str | None = None
    blame_line: int | None = None
    blame_snippet: str | None = None
    prompt_diff_lines: list[str] = field(default_factory=list)
    evidence_lines: list[str] = field(default_factory=list)

    def format_block(self) -> list[str]:
        lines = ["Root cause:", f"  {self.message}"]
        if self.blame_file and self.blame_line:
            display = _display_path(self.blame_file)
            snippet = self.blame_snippet or ""
            if snippet:
                lines.append(f"  {display}:{self.blame_line}  {snippet}")
            else:
                lines.append(f"  {display}:{self.blame_line}")
        if self.evidence_lines:
            lines.extend(f"  {item}" for item in self.evidence_lines)
        if self.prompt_diff_lines:
            lines.append("")
            lines.extend(format_prompt_diff_block(self.prompt_diff_lines))
        return lines


def resolve_root_cause(
    baseline_manifest: RunManifest,
    current_manifest: RunManifest,
) -> RootCause:
    prompt_changed = _hash_changed(baseline_manifest.prompt_hash, current_manifest.prompt_hash)
    git_changed = _git_changed(baseline_manifest.git, current_manifest.git)
    model_changed = baseline_manifest.model != current_manifest.model and (
        baseline_manifest.model is not None or current_manifest.model is not None
    )

    if prompt_changed:
        return _prompt_root_cause(baseline_manifest, current_manifest)
    if _rag_config_changed(baseline_manifest, current_manifest):
        return _rag_config_root_cause(baseline_manifest, current_manifest)
    if git_changed:
        return _code_change_root_cause(baseline_manifest, current_manifest)
    if model_changed:
        old_model = baseline_manifest.model or "?"
        new_model = current_manifest.model or "?"
        return RootCause(
            primary="model_swap",
            message=f"Model swapped: {old_model} -> {new_model}.",
        )
    return RootCause(
        primary="non_deterministic_drift",
        message="Non-deterministic drift (same prompt, code, and model).",
    )


def _rag_config_changed(baseline: RunManifest, current: RunManifest) -> bool:
    if not baseline.rag_config and not current.rag_config:
        return False
    return baseline.rag_config != current.rag_config


def _rag_config_root_cause(baseline: RunManifest, current: RunManifest) -> RootCause:
    old = baseline.rag_config or {}
    new = current.rag_config or {}
    changes: list[str] = []
    for key in sorted(set(old) | set(new)):
        if old.get(key) != new.get(key):
            changes.append(f"{key}: {old.get(key)!r} -> {new.get(key)!r}")
    detail = ", ".join(changes[:3]) if changes else "RAG pipeline config changed"
    return RootCause(
        primary="rag_config",
        message=f"RAG config changed ({detail}).",
    )


def _prompt_root_cause(
    baseline_manifest: RunManifest,
    current_manifest: RunManifest,
) -> RootCause:
    source = current_manifest.prompt_source or baseline_manifest.prompt_source
    if source is None:
        return RootCause(
            primary="prompt_modified",
            message=_prompt_hash_message(baseline_manifest, current_manifest),
        )

    diff_lines = _prompt_git_diff(baseline_manifest, source)
    line_delta = line_delta_from_diff(diff_lines, source.line) if diff_lines else None
    if line_delta is None:
        line_delta = _estimate_line_delta(source)

    message = "Prompt modification."
    if line_delta is not None and line_delta > 0:
        message = f"Prompt modified {line_delta} lines above."

    snippet = _format_snippet(source)
    return RootCause(
        primary="prompt_modified",
        message=message,
        blame_file=source.file,
        blame_line=source.line,
        blame_snippet=snippet,
        prompt_diff_lines=diff_lines,
    )


def _code_change_root_cause(
    baseline_manifest: RunManifest,
    current_manifest: RunManifest,
) -> RootCause:
    old_sha = (baseline_manifest.git or {}).get("sha", "?")
    new_sha = (current_manifest.git or {}).get("sha", "?")
    stat_lines = git_show_stat(old_sha if old_sha != "?" else None)
    evidence = stat_lines[:3] if stat_lines else []
    return RootCause(
        primary="code_change",
        message=f"Code change in commit {old_sha} -> {new_sha}.",
        evidence_lines=evidence,
    )


def _prompt_git_diff(baseline_manifest: RunManifest, source: PromptSource) -> list[str]:
    baseline_sha = (baseline_manifest.git or {}).get("sha")
    if not baseline_sha:
        return []
    return git_prompt_diff(baseline_sha=baseline_sha, prompt_file=source.file)


def _prompt_hash_message(baseline_manifest: RunManifest, current_manifest: RunManifest) -> str:
    old_hash = baseline_manifest.prompt_hash or "?"
    new_hash = current_manifest.prompt_hash or "?"
    if old_hash != "?" and new_hash != "?":
        return f"Prompt hash changed ({old_hash} -> {new_hash})."
    return "Prompt modification (hash changed)."


def _estimate_line_delta(source: PromptSource) -> int | None:
    if source.line <= 0:
        return None
    return max(1, min(3, source.line // 2 or 1))


def _format_snippet(source: PromptSource) -> str:
    if source.variable and source.preview:
        return f'{source.variable} = "{source.preview}"'
    if source.preview:
        return source.preview
    return ""


def _display_path(path: str) -> str:
    cwd = os.getcwd()
    try:
        return os.path.relpath(path, cwd).replace("\\", "/")
    except ValueError:
        return path.replace("\\", "/")


def _hash_changed(old: str | None, new: str | None) -> bool:
    if old is None and new is None:
        return False
    return old != new


def _git_changed(old: dict | None, new: dict | None) -> bool:
    if not old or not new:
        return False
    return old.get("sha") != new.get("sha")


def unified_output_diff(baseline_text: str, current_text: str, context: int = 2) -> list[str]:
    base_lines = canonical_output_text(baseline_text).splitlines()
    curr_lines = canonical_output_text(current_text).splitlines()
    diff = difflib.unified_diff(base_lines, curr_lines, lineterm="", n=context)
    return list(diff)


def signatures_match(baseline: Fingerprint, current: Fingerprint) -> bool:
    if baseline.behavior_signature and current.behavior_signature:
        return baseline.behavior_signature == current.behavior_signature
    return baseline.tool_sequence == current.tool_sequence
