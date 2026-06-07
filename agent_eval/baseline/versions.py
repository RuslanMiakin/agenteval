from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from agent_eval.baseline.schema import Baseline, load_baseline, save_baseline
from agent_eval.config import (
    BASELINE_FILE,
    BaselineLayout,
    ensure_agent_eval_dir,
    resolve_baseline_layout,
)

VERSION_PATTERN = re.compile(r"^v(\d+)$")


@dataclass
class BaselinePointer:
    active: str
    agent_name: str
    branch: str | None = None

    def to_dict(self) -> dict[str, object]:
        data: dict[str, object] = {
            "pointer": True,
            "active": self.active,
            "agent_name": self.agent_name,
        }
        if self.branch:
            data["branch"] = self.branch
        return data


@dataclass
class VersionEntry:
    version: str
    path: Path
    baseline: Baseline
    active: bool
    branch: str | None = None


def _layout(
    *,
    path: Path | None = None,
    branch: str | None = None,
    auto_branch: bool = True,
) -> BaselineLayout:
    return resolve_baseline_layout(path=path, branch=branch, auto_branch=auto_branch)


def baselines_dir(
    *,
    branch: str | None = None,
    auto_branch: bool = True,
) -> Path:
    layout = _layout(branch=branch, auto_branch=auto_branch)
    layout.baselines_dir.mkdir(parents=True, exist_ok=True)
    return layout.baselines_dir


def is_pointer_file(path: Path) -> bool:
    if not path.exists():
        return False
    data = json.loads(path.read_text(encoding="utf-8"))
    return bool(data.get("pointer"))


def read_pointer(
    path: Path | None = None,
    *,
    branch: str | None = None,
    auto_branch: bool = True,
) -> BaselinePointer | None:
    target = path or _layout(branch=branch, auto_branch=auto_branch).pointer_file
    if not target.exists():
        return None
    data = json.loads(target.read_text(encoding="utf-8"))
    if not data.get("pointer"):
        return None
    return BaselinePointer(
        active=data["active"],
        agent_name=data["agent_name"],
        branch=data.get("branch"),
    )


def write_pointer(
    pointer: BaselinePointer,
    path: Path | None = None,
    *,
    branch: str | None = None,
    auto_branch: bool = True,
) -> None:
    target = path or _layout(branch=branch, auto_branch=auto_branch).pointer_file
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(pointer.to_dict(), indent=2) + "\n", encoding="utf-8")


def resolve_active_baseline_path(
    path: Path | None = None,
    *,
    branch: str | None = None,
    auto_branch: bool = True,
) -> Path:
    layout = _layout(path=path, branch=branch, auto_branch=auto_branch)
    target = layout.pointer_file
    if not target.exists():
        raise FileNotFoundError(f"No baseline at {target}")

    data = json.loads(target.read_text(encoding="utf-8"))
    if data.get("pointer"):
        version_path = layout.baselines_dir / f"{data['active']}.json"
        if not version_path.exists():
            raise FileNotFoundError(f"Active baseline version missing: {version_path}")
        return version_path
    return target


def load_active_baseline(
    path: Path | None = None,
    *,
    branch: str | None = None,
    auto_branch: bool = True,
) -> Baseline:
    return load_baseline(
        resolve_active_baseline_path(path, branch=branch, auto_branch=auto_branch)
    )


def next_version_name(
    *,
    branch: str | None = None,
    auto_branch: bool = True,
) -> str:
    versions = list_version_files(branch=branch, auto_branch=auto_branch)
    if not versions:
        return "v1"
    max_num = max(
        int(VERSION_PATTERN.match(v).group(1)) for v in versions if VERSION_PATTERN.match(v)
    )
    return f"v{max_num + 1}"


def list_version_files(
    *,
    branch: str | None = None,
    auto_branch: bool = True,
) -> list[str]:
    directory = baselines_dir(branch=branch, auto_branch=auto_branch)
    if not directory.exists():
        return []
    names: list[str] = []
    for path in sorted(directory.glob("v*.json")):
        if VERSION_PATTERN.match(path.stem):
            names.append(path.stem)
    return names


def save_versioned_baseline(
    baseline: Baseline,
    *,
    version: str | None = None,
    branch: str | None = None,
    auto_branch: bool = True,
) -> tuple[str, Path]:
    ensure_agent_eval_dir()
    layout = _layout(branch=branch, auto_branch=auto_branch)
    version_name = version or next_version_name(branch=branch, auto_branch=auto_branch)
    layout.baselines_dir.mkdir(parents=True, exist_ok=True)
    version_path = layout.baselines_dir / f"{version_name}.json"
    save_baseline(baseline, version_path)
    write_pointer(
        BaselinePointer(
            active=version_name,
            agent_name=baseline.agent_name,
            branch=layout.branch,
        ),
        path=layout.pointer_file,
    )
    return version_name, version_path


def list_history(
    agent_name: str | None = None,
    *,
    branch: str | None = None,
    auto_branch: bool = True,
) -> list[VersionEntry]:
    layout = _layout(branch=branch, auto_branch=auto_branch)
    pointer = read_pointer(layout.pointer_file)
    active = pointer.active if pointer else None
    entries: list[VersionEntry] = []

    if layout.baselines_dir.exists():
        version_names = list_version_files(branch=branch, auto_branch=auto_branch)
        for version in sorted(version_names, key=lambda v: int(v[1:]), reverse=True):
            path = layout.baselines_dir / f"{version}.json"
            baseline = load_baseline(path)
            if agent_name and baseline.agent_name != agent_name:
                continue
            entries.append(
                VersionEntry(
                    version=version,
                    path=path,
                    baseline=baseline,
                    active=version == active,
                    branch=layout.branch,
                )
            )

    pointer_file = layout.pointer_file
    if not entries and pointer_file.exists() and not is_pointer_file(pointer_file):
        baseline = load_baseline(pointer_file)
        if agent_name is None or baseline.agent_name == agent_name:
            entries.append(
                VersionEntry(
                    version="v1",
                    path=pointer_file,
                    baseline=baseline,
                    active=True,
                    branch=layout.branch,
                )
            )

    if not entries and layout.pointer_file != BASELINE_FILE and not branch:
        return list_history(agent_name=agent_name, branch=None, auto_branch=False)

    return entries


def promote_version(
    version: str,
    *,
    agent_name: str | None = None,
    branch: str | None = None,
    auto_branch: bool = True,
) -> tuple[Baseline, Baseline | None]:
    layout = _layout(branch=branch, auto_branch=auto_branch)
    path = layout.baselines_dir / f"{version}.json"
    if not path.exists():
        raise FileNotFoundError(f"Baseline version not found: {version}")
    baseline = load_baseline(path)
    if agent_name and baseline.agent_name != agent_name:
        raise ValueError(
            f"Version {version} belongs to '{baseline.agent_name}', not '{agent_name}'"
        )

    previous: Baseline | None = None
    try:
        previous = load_active_baseline(
            layout.pointer_file,
            branch=branch,
            auto_branch=auto_branch,
        )
    except FileNotFoundError:
        previous = None

    write_pointer(
        BaselinePointer(
            active=version,
            agent_name=baseline.agent_name,
            branch=layout.branch,
        ),
        path=layout.pointer_file,
    )
    return baseline, previous


def load_version(
    version: str,
    *,
    branch: str | None = None,
    auto_branch: bool = True,
) -> Baseline:
    layout = _layout(branch=branch, auto_branch=auto_branch)
    path = layout.baselines_dir / f"{version}.json"
    if not path.exists():
        raise FileNotFoundError(f"Baseline version not found: {version}")
    return load_baseline(path)
