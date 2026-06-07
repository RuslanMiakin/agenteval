from __future__ import annotations

from pathlib import Path

import pytest

from agent_eval.baseline.create import create_baseline
from agent_eval.baseline.diff import compare_baselines, format_baseline_diff
from agent_eval.baseline.promote import promote_baseline
from agent_eval.baseline.versions import load_version
from agent_eval.check.verdict import run_check
from agent_eval.core.models import RunManifest
from agent_eval.core.trace import Trace
from agent_eval.storage.sqlite import SQLiteBackend


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".agent-eval").mkdir()
    return tmp_path


def _run(storage: SQLiteBackend, *, path: list[str], quality: float, output: str) -> None:
    with Trace(agent_name="order-bot", storage=storage, auto_check=False) as tr:
        for name in path:
            kind = "retrieval" if name == "retrieve" else "tool_call" if name != "answer" else "llm"
            tr.step(name, type=kind, output=output)
        tr.score("quality", quality)
        tr._output = output


def test_baseline_diff_versions(workspace: Path) -> None:
    db = workspace / ".agent-eval" / "runs.db"
    storage = SQLiteBackend(db)

    _run(storage, path=["retrieve", "search_orders", "answer"], quality=0.82, output="ok v1")
    create_baseline(agent_name="order-bot", storage=storage, tag="v1")

    _run(storage, path=["search_web", "answer"], quality=0.71, output="bad v2")
    create_baseline(agent_name="order-bot", storage=storage, tag="v2")

    left = load_version("v1", auto_branch=False)
    right = load_version("v2", auto_branch=False)
    diff = compare_baselines(left, right, left_label="v1", right_label="v2")
    assert diff.changed
    assert diff.path_changed
    text = format_baseline_diff(diff, verbose=True)
    assert "v1 -> v2" in text
    assert "search_web" in text


def test_score_drift_triggers_regression(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agent_eval.check.score_drift import reset_score_drift_cache

    monkeypatch.setenv("AGENT_EVAL_SCORE_DRIFT", "0.05")
    reset_score_drift_cache()
    db = workspace / ".agent-eval" / "runs.db"
    storage = SQLiteBackend(db)

    _run(
        storage,
        path=["retrieve", "search_orders", "answer"],
        quality=0.82,
        output="Order #12345 shipped yesterday via FedEx.",
    )
    create_baseline(agent_name="order-bot", storage=storage)

    _run(
        storage,
        path=["retrieve", "search_orders", "answer"],
        quality=0.71,
        output="Order #12345 shipped yesterday via FedEx.",
    )
    result = run_check(agent_name="order-bot", emit=False)
    assert result.broken
    assert "Score drift" in result.report_text


def test_rag_config_in_manifest(workspace: Path) -> None:
    db = workspace / ".agent-eval" / "runs.db"
    storage = SQLiteBackend(db)
    with Trace(agent_name="docs-bot", storage=storage, auto_check=False) as tr:
        tr.set_rag_config(chunk_size=512, embedder="mock-embed")
        tr.step("retrieve", type="retrieval", output=["doc"])
        tr.step("answer", type="llm", output="ok")
        tr._output = "ok"
    run = storage.list_runs(agent_name="docs-bot")[0]
    assert run.manifest.rag_config == {"chunk_size": 512, "embedder": "mock-embed"}


def test_rag_config_root_cause() -> None:
    from agent_eval.blame.root_cause import resolve_root_cause

    baseline = RunManifest(rag_config={"chunk_size": 512, "embedder": "v1"})
    current = RunManifest(rag_config={"chunk_size": 2048, "embedder": "v1"})
    cause = resolve_root_cause(baseline, current)
    assert cause.primary == "rag_config"
    assert "chunk_size" in cause.message


def test_promote_returns_diff_report(workspace: Path) -> None:
    db = workspace / ".agent-eval" / "runs.db"
    storage = SQLiteBackend(db)

    _run(storage, path=["retrieve", "answer"], quality=0.9, output="a")
    create_baseline(agent_name="order-bot", storage=storage, tag="v1")

    _run(storage, path=["search_web", "answer"], quality=0.8, output="b")
    create_baseline(agent_name="order-bot", storage=storage, tag="v2")

    result = promote_baseline("v1", storage=storage)
    assert result.baseline.agent_name == "order-bot"
    assert result.diff_report is not None
    assert "search_web" in result.diff_report
