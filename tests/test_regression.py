from __future__ import annotations

from pathlib import Path

import pytest

from agent_eval.baseline.create import create_baseline, get_baseline
from agent_eval.check.verdict import run_check, run_explain
from agent_eval.core.prompt_source import prompt_source_for_variable
from agent_eval.core.trace import Trace
from agent_eval.fingerprint.v2 import extract_fingerprint, render_path
from agent_eval.storage.sqlite import SQLiteBackend


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    agent_dir = tmp_path / ".agent-eval"
    agent_dir.mkdir()
    return tmp_path


def _good_run(storage: SQLiteBackend) -> str:
    source = prompt_source_for_variable(
        Path("agents/order_bot.py"),
        "SYSTEM_PROMPT",
        "Look up orders in the internal database.",
    )
    with Trace(agent_name="order-bot", storage=storage, auto_check=False) as tr:
        tr.set_prompt("Look up orders in the internal database.", source=source)
        tr.set_model("mock")
        tr.set_input("Where is order #12345?")
        tr.step("retrieve", type="retrieval", input="q", output=["kb"])
        tr.step("search_orders", type="tool_call", input={"order_id": "12345"}, output={"ok": True})
        tr.step("answer", type="llm", input="q", output="Order #12345 shipped yesterday via FedEx.")
        tr.score("quality", 0.82)
        tr._output = "Order #12345 shipped yesterday via FedEx."
    runs = storage.list_runs(agent_name="order-bot", limit=1)
    return runs[0].id


def _bad_run(storage: SQLiteBackend) -> str:
    source = prompt_source_for_variable(
        Path("agents/order_bot.py"),
        "SYSTEM_PROMPT",
        "Search the web for order information.",
    )
    with Trace(agent_name="order-bot", storage=storage, auto_check=False) as tr:
        tr.set_prompt("Search the web for order information.", source=source)
        tr.set_model("mock")
        tr.set_input("Where is order #12345?")
        tr.step("search_web", type="tool_call", input={"query": "orders"}, output=["web"])
        tr.step(
            "answer",
            type="llm",
            input="q",
            output="I couldn't find order #12345. Try checking your email.",
        )
        tr.score("quality", 0.71)
        tr._output = "I couldn't find order #12345. Try checking your email."
    runs = storage.list_runs(agent_name="order-bot", limit=1)
    return runs[0].id


def test_fingerprint_signature_stable(workspace: Path) -> None:
    db = workspace / ".agent-eval" / "runs.db"
    storage = SQLiteBackend(db)
    run_id = _good_run(storage)
    steps = storage.get_steps(run_id)
    run = storage.get_run(run_id)
    assert run is not None
    fp1 = extract_fingerprint(steps, run)
    fp2 = extract_fingerprint(steps, run)
    assert fp1.behavior_signature == fp2.behavior_signature
    assert render_path(fp1.tool_sequence) == "retrieve -> search_orders -> answer"


def test_baseline_create(workspace: Path) -> None:
    db = workspace / ".agent-eval" / "runs.db"
    storage = SQLiteBackend(db)
    _good_run(storage)
    baseline = create_baseline(agent_name="order-bot", storage=storage)
    assert baseline.agent_name == "order-bot"
    assert baseline.cases[0].fingerprint.tool_sequence == [
        "retrieve",
        "search_orders",
        "answer",
    ]
    path = workspace / ".agent-eval" / "baseline.json"
    assert path.exists()
    loaded = get_baseline(path)
    assert loaded.source_run_id == baseline.source_run_id


def test_check_detects_regression(workspace: Path) -> None:
    db = workspace / ".agent-eval" / "runs.db"
    storage = SQLiteBackend(db)
    _good_run(storage)
    create_baseline(agent_name="order-bot", storage=storage)
    _bad_run(storage)

    result = run_check(agent_name="order-bot", emit=False)
    assert result.broken
    assert "Regression detected." in result.report_text
    assert "retrieve -> search_orders -> answer" in result.report_text
    assert "search_web -> answer" in result.report_text
    assert "Root cause:" in result.report_text
    assert result.exit_code == 1


def test_check_passes_when_unchanged(workspace: Path) -> None:
    db = workspace / ".agent-eval" / "runs.db"
    storage = SQLiteBackend(db)
    _good_run(storage)
    create_baseline(agent_name="order-bot", storage=storage)
    _good_run(storage)

    result = run_check(agent_name="order-bot", emit=False)
    assert not result.broken
    assert result.exit_code == 0


def test_explain_includes_output_diff(workspace: Path) -> None:
    db = workspace / ".agent-eval" / "runs.db"
    storage = SQLiteBackend(db)
    _good_run(storage)
    create_baseline(agent_name="order-bot", storage=storage)
    _bad_run(storage)

    result = run_explain(agent_name="order-bot", emit=False)
    assert "Output:" in result.report_text
    assert "FedEx" in result.report_text
