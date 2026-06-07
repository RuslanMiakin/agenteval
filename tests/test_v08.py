from __future__ import annotations

from pathlib import Path

import pytest

from agent_eval.baseline.create import create_baseline
from agent_eval.check.regression import detect_error_drift, efficiency_degraded
from agent_eval.check.score_drift import reset_score_drift_cache
from agent_eval.check.verdict import run_check
from agent_eval.core.models import RunStatus, StepType
from agent_eval.core.trace import Trace
from agent_eval.diff.engine import ComparisonResult
from agent_eval.explain.report import format_check_report
from agent_eval.fingerprint.v2 import Fingerprint
from agent_eval.storage.sqlite import SQLiteBackend


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".agent-eval").mkdir()
    reset_score_drift_cache()
    monkeypatch.setenv("AGENT_EVAL_SCORE_DRIFT", "0.05")
    reset_score_drift_cache()
    return tmp_path


def _run(
    storage: SQLiteBackend,
    *,
    quality: float | None = None,
    error: str | None = None,
    status: RunStatus = RunStatus.OK,
) -> None:
    with Trace(agent_name="order-bot", storage=storage, auto_check=False) as tr:
        tr.step("retrieve", type=StepType.RETRIEVAL)
        tr.step("search_orders", type=StepType.TOOL_CALL)
        tr.step("answer", type=StepType.LLM, output="ok")
        if quality is not None:
            tr.score("quality", quality)
        tr._output = "ok"
        if error:
            tr._status = status
            tr._error = error


def test_error_drift_fails_check(workspace: Path) -> None:
    db = workspace / ".agent-eval" / "runs.db"
    storage = SQLiteBackend(db)
    _run(storage, quality=0.82)
    create_baseline(agent_name="order-bot", storage=storage)

    _run(
        storage,
        quality=0.82,
        error="TimeoutError: model request timed out",
        status=RunStatus.ERROR,
    )

    result = run_check(agent_name="order-bot", emit=False)
    assert result.broken
    assert result.comparison is not None
    assert result.comparison.error_drift
    assert result.comparison.verdict == "FAIL"
    assert "Error drift" in result.report_text
    assert result.exit_code == 1


def test_warn_on_soft_quality_drop(workspace: Path) -> None:
    db = workspace / ".agent-eval" / "runs.db"
    storage = SQLiteBackend(db)
    _run(storage, quality=0.82)
    create_baseline(agent_name="order-bot", storage=storage)

    _run(storage, quality=0.78)

    result = run_check(agent_name="order-bot", emit=False)
    assert not result.broken
    assert result.comparison is not None
    assert result.comparison.warned
    assert result.comparison.verdict == "WARN"
    assert result.exit_code == 0
    assert "Behavior warning" in result.report_text
    assert "WARN" in result.report_text


def test_detect_error_drift_helper() -> None:
    baseline = Fingerprint(error_patterns=[])
    current = Fingerprint(error_patterns=["TimeoutError: request timed out"])
    from agent_eval.core.models import Run, RunManifest, RunStatus

    run = Run(
        id="1",
        timestamp="t",
        agent_name="a",
        status=RunStatus.ERROR,
        input="q",
        output=None,
        error="TimeoutError: request timed out",
        manifest=RunManifest(),
        duration_ms=1,
    )
    drift, patterns = detect_error_drift(baseline, current, run)
    assert drift
    assert patterns


def test_efficiency_degraded_quality_soft_drop() -> None:
    assert efficiency_degraded({"quality_soft_drop": -0.03})
    assert not efficiency_degraded({"tool_efficiency_pct": 10})


def test_warn_report_format() -> None:
    from agent_eval.blame.root_cause import RootCause

    result = ComparisonResult(
        broken=False,
        warned=True,
        expected_path="retrieve -> answer",
        actual_path="retrieve -> answer",
        path_changed=False,
        output_changed=False,
        signature_changed=False,
        root_cause=RootCause(primary="none", message="Quality softened."),
        impact={"quality_baseline": 0.82, "quality_current": 0.78, "quality_soft_drop": -0.04},
    )
    text = format_check_report(result)
    assert "WARN" in text
    assert "Behavior warning" in text
