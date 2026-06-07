from __future__ import annotations

import hashlib
import inspect
import platform
import subprocess
import sys
from typing import Any

from agent_eval._version import __version__
from agent_eval.core.models import PromptSource, RunManifest


def sha256_text(text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def prompt_source_from_caller(variable: str, value: str) -> PromptSource:
    frame = inspect.currentframe()
    if frame is None or frame.f_back is None:
        return PromptSource(file="<unknown>", line=0, variable=variable, preview=_preview(value))
    caller = frame.f_back
    info = inspect.getframeinfo(caller)
    return PromptSource(
        file=info.filename,
        line=info.lineno,
        variable=variable,
        preview=_preview(value),
    )


def prompt_source_from_globals(
    module_globals: dict[str, Any],
    variable: str,
) -> PromptSource | None:
    if variable not in module_globals:
        return None
    value = module_globals[variable]
    if not isinstance(value, str):
        return None
    frame = inspect.currentframe()
    if frame is None or frame.f_back is None:
        return PromptSource(file="<unknown>", line=0, variable=variable, preview=_preview(value))
    caller = frame.f_back
    for item in inspect.stack()[1:]:
        if item.frame is caller:
            return PromptSource(
                file=item.filename,
                line=item.lineno,
                variable=variable,
                preview=_preview(value),
            )
    info = inspect.getframeinfo(caller)
    return PromptSource(
        file=info.filename,
        line=info.lineno,
        variable=variable,
        preview=_preview(value),
    )


def _preview(text: str, limit: int = 80) -> str:
    one_line = " ".join(text.split())
    if len(one_line) <= limit:
        return one_line
    return one_line[: limit - 3] + "..."


def detect_git() -> dict[str, Any] | None:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = (
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            != ""
        )
        return {"sha": sha[:12], "branch": branch, "dirty": dirty}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def build_manifest(
    *,
    prompt: str | None = None,
    prompt_source: PromptSource | None = None,
    model: str | None = None,
    rag_config: dict[str, Any] | None = None,
) -> RunManifest:
    manifest = RunManifest(
        agent_eval_version=__version__,
        git=detect_git(),
        model=model,
        python_version=sys.version.split()[0],
        platform=f"{sys.platform}-{platform.machine()}",
    )
    if prompt is not None:
        manifest.prompt_hash = sha256_text(prompt)
    if prompt_source is not None:
        manifest.prompt_source = prompt_source
    if rag_config:
        manifest.rag_config = rag_config
    return manifest
