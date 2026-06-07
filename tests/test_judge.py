from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_eval.check.verdict import run_explain
from agent_eval.judge.llm_judge import (
    JudgeError,
    JudgeResult,
    evaluate_run,
    resolve_judge_api_key,
    resolve_judge_model,
)
from agent_eval.settings import load_settings
from agent_eval.storage.sqlite import SQLiteBackend
from tests.test_regression import _good_run, create_baseline


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".agent-eval").mkdir()
    return tmp_path


def test_judge_settings_from_config(workspace: Path) -> None:
    config = workspace / ".agent-eval" / "config.toml"
    config.write_text(
        "[judge]\nmodel = gpt-4o-mini\napi_key = test-key\nbase_url = https://example.test/v1\n",
        encoding="utf-8",
    )
    settings = load_settings(config)
    assert settings.judge_model == "gpt-4o-mini"
    assert settings.judge_api_key == "test-key"
    assert settings.judge_base_url == "https://example.test/v1"


def test_resolve_judge_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_EVAL_JUDGE_MODEL", "env-model")
    monkeypatch.setenv("AGENT_EVAL_JUDGE_API_KEY", "env-key")
    assert resolve_judge_model(config_model="cfg-model") == "env-model"
    assert resolve_judge_api_key(config_api_key="cfg-key") == "env-key"


class _FakeMessage:
    content = json.dumps(
        {"score": 8, "summary": "Answer is grounded and complete.", "issues": ["Minor tone issue"]}
    )


class _FakeChoice:
    message = _FakeMessage()


class _FakeResponse:
    choices = [_FakeChoice()]


class _FakeCompletions:
    def create(self, **kwargs: object) -> _FakeResponse:
        return _FakeResponse()


class _FakeChat:
    completions = _FakeCompletions()


class FakeOpenAIClient:
    chat = _FakeChat()


def test_evaluate_run_parses_judge_json() -> None:
    from agent_eval.core.models import Run, RunManifest, RunStatus, Step, StepType

    run = Run(
        id="r1",
        timestamp="2025-01-01T00:00:00Z",
        agent_name="order-bot",
        status=RunStatus.OK,
        input="Where is order #12345?",
        output="Order #12345 shipped yesterday.",
        manifest=RunManifest(),
        duration_ms=10,
    )
    steps = [
        Step(
            id="s1",
            run_id="r1",
            step_index=0,
            name="answer",
            type=StepType.LLM,
            output="Order #12345 shipped yesterday.",
        )
    ]
    result = evaluate_run(
        run,
        steps,
        model="judge-model",
        api_key="test",
        client=FakeOpenAIClient(),
    )
    assert result.score == 8.0
    assert "grounded" in result.summary
    assert result.issues == ["Minor tone issue"]
    assert result.model == "judge-model"


def test_with_judge_appends_report(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = workspace / ".agent-eval" / "config.toml"
    config.write_text("[judge]\nmodel = gpt-4o-mini\napi_key = test-key\n", encoding="utf-8")
    monkeypatch.setenv("AGENT_EVAL_JUDGE_API_KEY", "env-key")

    db = workspace / ".agent-eval" / "runs.db"
    storage = SQLiteBackend(db)
    _good_run(storage)
    create_baseline(agent_name="order-bot", storage=storage)

    monkeypatch.setattr(
        "agent_eval.check.verdict.evaluate_run",
        lambda run, steps, **kwargs: JudgeResult(
            score=9,
            summary="Looks good.",
            issues=[],
            model=kwargs["model"],
        ),
    )

    result = run_explain(agent_name="order-bot", emit=False, with_judge=True)
    assert "Judge review" in result.report_text
    assert result.json_payload["judge"]["score"] == 9
    assert result.exit_code == 0


def test_with_judge_requires_model(workspace: Path) -> None:
    db = workspace / ".agent-eval" / "runs.db"
    storage = SQLiteBackend(db)
    _good_run(storage)
    create_baseline(agent_name="order-bot", storage=storage)

    with pytest.raises(JudgeError, match="no model configured"):
        run_explain(agent_name="order-bot", emit=False, with_judge=True)
