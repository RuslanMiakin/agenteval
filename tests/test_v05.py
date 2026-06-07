from __future__ import annotations

from pathlib import Path

import pytest

from agent_eval.baseline.create import create_baseline, get_baseline
from agent_eval.baseline.versions import read_pointer
from agent_eval.blame.git_diff import (
    format_prompt_diff_block,
    line_delta_from_diff,
)
from agent_eval.blame.root_cause import resolve_root_cause
from agent_eval.check.verdict import run_check
from agent_eval.config import resolve_baseline_layout, sanitize_branch_name
from agent_eval.core.models import PromptSource, RunManifest
from agent_eval.core.trace import Trace
from agent_eval.storage.sqlite import SQLiteBackend


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".agent-eval").mkdir()
    return tmp_path


def _good_run(storage: SQLiteBackend) -> None:
    with Trace(agent_name="order-bot", storage=storage, auto_check=False) as tr:
        tr.step("retrieve", type="retrieval")
        tr.step("search_orders", type="tool_call")
        tr.step("answer", type="llm", output="ok")
        tr._output = "ok"


def test_sanitize_branch_name() -> None:
    assert sanitize_branch_name("feature/foo") == "feature--foo"
    assert sanitize_branch_name("main") == "main"


def test_branch_baseline_isolated(workspace: Path) -> None:
    db = workspace / ".agent-eval" / "runs.db"
    storage = SQLiteBackend(db)
    _good_run(storage)

    create_baseline(agent_name="order-bot", storage=storage, branch="feature/x")
    branch_root = workspace / ".agent-eval" / "branches" / "feature--x"
    assert (branch_root / "baseline.json").exists()
    assert (branch_root / "baselines" / "v1.json").exists()

    pointer = read_pointer(branch="feature/x", auto_branch=True)
    assert pointer is not None
    assert pointer.branch == "feature/x"

    create_baseline(agent_name="order-bot", storage=storage)
    assert (workspace / ".agent-eval" / "baseline.json").exists()

    branch_path = resolve_baseline_layout(branch="feature/x").pointer_file
    root_path = resolve_baseline_layout(auto_branch=False).pointer_file
    assert branch_path != root_path
    assert get_baseline(branch="feature/x", auto_branch=True).agent_name == "order-bot"


def test_auto_branch_resolution(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agent_eval import config

    monkeypatch.setattr(config, "detect_current_branch", lambda: "feature/x")
    db = workspace / ".agent-eval" / "runs.db"
    storage = SQLiteBackend(db)
    _good_run(storage)
    create_baseline(agent_name="order-bot", storage=storage, branch="feature/x")

    layout = resolve_baseline_layout(auto_branch=True)
    assert layout.branch == "feature/x"
    assert layout.pointer_file.name == "baseline.json"


def test_line_delta_from_diff() -> None:
    diff = [
        "@@ -15,3 +15,3 @@",
        '-SYSTEM_PROMPT = "Look up orders"',
        '+SYSTEM_PROMPT = "Search the web"',
    ]
    assert line_delta_from_diff(diff, 18) == 3


def test_format_prompt_diff_block() -> None:
    block = format_prompt_diff_block(["-old", "+new"])
    assert block[0] == "Prompt diff (git):"
    assert "  -old" in block


def test_root_cause_includes_git_prompt_diff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "agent_eval.blame.root_cause.git_prompt_diff",
        lambda **kwargs: ["-old prompt", "+new prompt"],
    )
    baseline = RunManifest(
        prompt_hash="sha256:aaa",
        git={"sha": "abc123", "branch": "main"},
        prompt_source=PromptSource(
            file="examples/order_bot/run.py",
            line=18,
            variable="SYSTEM_PROMPT",
            preview="Look up orders",
        ),
    )
    current = RunManifest(
        prompt_hash="sha256:bbb",
        git={"sha": "def456", "branch": "main"},
        prompt_source=PromptSource(
            file="examples/order_bot/run.py",
            line=18,
            variable="SYSTEM_PROMPT",
            preview="Search the web",
        ),
    )
    cause = resolve_root_cause(baseline, current)
    assert cause.prompt_diff_lines
    block = cause.format_block()
    assert any("Prompt diff (git):" in line for line in block)


def test_check_uses_branch_baseline(workspace: Path) -> None:
    db = workspace / ".agent-eval" / "runs.db"
    storage = SQLiteBackend(db)
    _good_run(storage)
    create_baseline(agent_name="order-bot", storage=storage, branch="feature/pr")

    with Trace(agent_name="order-bot", storage=storage, auto_check=False) as tr:
        tr.step("search_web", type="tool_call")
        tr.step("answer", type="llm", output="bad")
        tr._output = "bad"

    result = run_check(agent_name="order-bot", branch="feature/pr", auto_branch=True, emit=False)
    assert result.broken
