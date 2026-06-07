from __future__ import annotations

from pathlib import Path

import pytest

from agent_eval.baseline.create import create_baseline
from agent_eval.baseline.promote import promote_baseline
from agent_eval.baseline.versions import list_history, read_pointer
from agent_eval.check.verdict import run_check
from agent_eval.core.evaluator import run_evaluator
from agent_eval.core.models import Run, RunStatus
from agent_eval.core.trace import Trace
from agent_eval.fingerprint.v2 import extract_fingerprint
from agent_eval.rag.structural import rag_regression
from agent_eval.storage.sqlite import SQLiteBackend


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".agent-eval").mkdir()
    return tmp_path


def _rag_run(storage: SQLiteBackend, *, chunks: int = 2) -> None:
    chunk_list = [{"source": "policy.pdf", "text": "policy"}] * chunks
    with Trace(agent_name="docs-bot", storage=storage, auto_check=False) as tr:
        tr.step(
            "retrieve",
            type="retrieval",
            input="q",
            output=chunk_list,
            metadata={
                "chunk_count": chunks,
                "source_ids": ["policy.pdf", "faq.pdf"][:chunks],
                "context_tokens": 800,
            },
        )
        tr.step("answer", type="llm", output="Answer [policy.pdf]")
        tr._output = "Answer [policy.pdf]"


def test_baseline_history_and_promote(workspace: Path) -> None:
    db = workspace / ".agent-eval" / "runs.db"
    storage = SQLiteBackend(db)

    with Trace(agent_name="order-bot", storage=storage, auto_check=False) as tr:
        tr.step("retrieve", type="retrieval")
        tr.step("answer", type="llm", output="ok")
        tr._output = "ok"
    create_baseline(agent_name="order-bot", storage=storage)

    pointer = read_pointer()
    assert pointer is not None
    assert pointer.active == "v1"

    with Trace(agent_name="order-bot", storage=storage, auto_check=False) as tr:
        tr.step("search_web", type="tool_call")
        tr.step("answer", type="llm", output="bad")
        tr._output = "bad"
    runs = storage.list_runs(agent_name="order-bot", limit=1)
    promote_baseline("v1", storage=storage)

    history = list_history(agent_name="order-bot")
    assert len(history) >= 1
    result = run_check(agent_name="order-bot", run_id=runs[0].id, emit=False)
    assert result.broken


def test_evaluators() -> None:
    run = Run(
        id="1",
        timestamp="t",
        agent_name="a",
        status=RunStatus.OK,
        input="q",
        output="Paris",
        manifest=__import__("agent_eval.core.models", fromlist=["RunManifest"]).RunManifest(),
        duration_ms=1,
    )
    assert run_evaluator("exact_match", run, expected="Paris")["pass"] is True
    assert run_evaluator("contains", run, expected="Par")["pass"] is True


def test_rag_mode_fingerprint(workspace: Path) -> None:
    db = workspace / ".agent-eval" / "runs.db"
    storage = SQLiteBackend(db)
    _rag_run(storage, chunks=2)
    run = storage.list_runs(agent_name="docs-bot", limit=1)[0]
    steps = storage.get_steps(run.id)
    fp = extract_fingerprint(steps, run, mode="rag")
    assert fp.rag is not None
    assert fp.rag.chunks_retrieved == 2
    assert fp.signature_algorithm == "sig_rag_v1"

    create_baseline(agent_name="docs-bot", storage=storage, mode="rag")
    _rag_run(storage, chunks=1)
    result = run_check(agent_name="docs-bot", emit=False)
    assert result.broken
    assert "Retrieval changed" in result.report_text


def test_rag_regression_empty_retrieval() -> None:
    from agent_eval.fingerprint.v2 import RagFingerprint

    base = RagFingerprint(chunks_retrieved=5, empty_retrieval=False, citation_count=2)
    curr = RagFingerprint(chunks_retrieved=0, empty_retrieval=True, citation_count=0)
    assert rag_regression(base, curr)
