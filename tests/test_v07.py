from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_eval.check.score_drift import reset_score_drift_cache, score_drift_threshold
from agent_eval.check.verdict import run_explain
from agent_eval.settings import ensure_config_file, load_settings
from agent_eval.storage.sqlite import SQLiteBackend
from tests.test_regression import _bad_run, _good_run, create_baseline


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".agent-eval").mkdir()
    reset_score_drift_cache()
    return tmp_path


def test_config_toml_score_drift(workspace: Path) -> None:
    config = ensure_config_file(workspace / ".agent-eval" / "config.toml")
    config.write_text("[check]\nscore_drift_threshold = 0.2\n", encoding="utf-8")
    reset_score_drift_cache()
    assert load_settings(config).score_drift_threshold == 0.2
    assert score_drift_threshold() == 0.2


def test_explain_json_payload(workspace: Path) -> None:
    db = workspace / ".agent-eval" / "runs.db"
    storage = SQLiteBackend(db)
    _good_run(storage)
    create_baseline(agent_name="order-bot", storage=storage)
    _bad_run(storage)

    result = run_explain(agent_name="order-bot", emit=False, as_json=True)
    payload = result.json_payload
    assert payload["verdict"] == "fail"
    assert payload["broken"] is True
    assert payload["behavior"]["path_changed"] is True
    assert payload["root_cause"]["primary"] == "prompt_modified"
    assert "search_web" in payload["fingerprint_v2_delta"]["tool_sequence"]["added"]
    assert payload["report_text"]


def test_explain_json_cli_shape(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = workspace / ".agent-eval" / "runs.db"
    storage = SQLiteBackend(db)
    _good_run(storage)
    create_baseline(agent_name="order-bot", storage=storage)
    _bad_run(storage)

    run_explain(agent_name="order-bot", as_json=True)
    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["behavior"]["baseline_path"] == ["retrieve", "search_orders", "answer"]
