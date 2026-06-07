from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DIR = Path(".agent-eval")
BASELINE_FILE = DEFAULT_DIR / "baseline.json"
BASELINES_DIR = DEFAULT_DIR / "baselines"
BRANCHES_DIR = DEFAULT_DIR / "branches"
DB_FILE = DEFAULT_DIR / "runs.db"
CONFIG_FILE = DEFAULT_DIR / "config.toml"

_BRANCH_UNSAFE = re.compile(r"[^\w.\-/]+")


@dataclass(frozen=True)
class BaselineLayout:
    pointer_file: Path
    baselines_dir: Path
    branch: str | None = None


def ensure_agent_eval_dir(base: Path | None = None) -> Path:
    root = base or DEFAULT_DIR
    root.mkdir(parents=True, exist_ok=True)
    return root


def sanitize_branch_name(branch: str) -> str:
    cleaned = branch.strip().replace("/", "--")
    cleaned = _BRANCH_UNSAFE.sub("_", cleaned)
    return cleaned or "unknown"


def detect_current_branch() -> str | None:
    try:
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    if branch == "HEAD":
        return None
    return branch


def resolve_baseline_layout(
    *,
    path: Path | None = None,
    branch: str | None = None,
    auto_branch: bool = True,
) -> BaselineLayout:
    if path is not None:
        return _layout_from_explicit_path(path)

    if branch:
        return _branch_layout(branch)

    if auto_branch:
        detected = detect_current_branch()
        if detected:
            candidate = _branch_layout(detected)
            if candidate.pointer_file.exists():
                return candidate

    return BaselineLayout(pointer_file=BASELINE_FILE, baselines_dir=BASELINES_DIR, branch=None)


def resolve_baseline_path(
    path: Path | None = None,
    *,
    branch: str | None = None,
    auto_branch: bool = True,
) -> Path:
    return resolve_baseline_layout(path=path, branch=branch, auto_branch=auto_branch).pointer_file


def resolve_baselines_dir(
    *,
    branch: str | None = None,
    auto_branch: bool = True,
) -> Path:
    return resolve_baseline_layout(branch=branch, auto_branch=auto_branch).baselines_dir


def resolve_db_path(base: Path | None = None) -> Path:
    if base is not None:
        return base / "runs.db"
    return DB_FILE


def _branch_layout(branch: str) -> BaselineLayout:
    safe = sanitize_branch_name(branch)
    root = BRANCHES_DIR / safe
    return BaselineLayout(
        pointer_file=root / "baseline.json",
        baselines_dir=root / "baselines",
        branch=branch,
    )


def _layout_from_explicit_path(path: Path) -> BaselineLayout:
    if path.name == "baseline.json" and path.parent.name == "baselines":
        return BaselineLayout(pointer_file=path, baselines_dir=path.parent)
    if path.parent.name == "baselines" and path.suffix == ".json":
        pointer = path.parent.parent / "baseline.json"
        return BaselineLayout(pointer_file=pointer, baselines_dir=path.parent)
    parent = path.parent
    versions = parent / "baselines"
    if versions.is_dir():
        return BaselineLayout(pointer_file=path, baselines_dir=versions)
    return BaselineLayout(pointer_file=path, baselines_dir=parent / "baselines")
