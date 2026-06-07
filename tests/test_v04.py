from __future__ import annotations

import pytest

from agent_eval.core.models import RunStatus, StepType, utc_now_iso
from agent_eval.core.trace import Trace
from agent_eval.export.formats import run_to_jsonl, run_to_otel_spans
from agent_eval.integrations.openclaw import instrument_openclaw
from agent_eval.storage.memory import InMemoryBackend


class _MockOpenClawAgent:
    def __init__(self) -> None:
        self.config = type("Cfg", (), {"system_prompt": "You are helpful"})()

    def run(self, message: str) -> object:
        return type(
            "Result",
            (),
            {
                "output": f"reply:{message}",
                "steps": [
                    {"name": "retrieve", "type": "retrieval", "output": ["doc1"]},
                    {"name": "answer", "type": "llm", "output": f"reply:{message}"},
                ],
            },
        )()


def test_openclaw_instrumentation() -> None:
    storage = InMemoryBackend()
    agent = _MockOpenClawAgent()
    original = agent.run

    def patched_run(message: str) -> object:
        with Trace(agent_name="openclaw-bot", storage=storage, auto_check=False) as tr:
            tr.set_input(message)
            tr.set_prompt(agent.config.system_prompt)
            result = original(message)
            tr.step("retrieve", type=StepType.RETRIEVAL, output=["doc1"])
            tr.step("answer", type=StepType.LLM, output=getattr(result, "output", result))
            tr._output = getattr(result, "output", result)
            return result

    agent.run = patched_run
    agent.run("hello")
    runs = storage.list_runs(agent_name="openclaw-bot")
    assert len(runs) == 1
    steps = storage.get_steps(runs[0].id)
    assert [s.name for s in steps] == ["retrieve", "answer"]

    instrument_openclaw(_MockOpenClawAgent(), agent_name="oc2", auto_check=False)


def test_otel_export() -> None:
    storage = InMemoryBackend()
    with Trace(agent_name="otel-bot", storage=storage, auto_check=False) as tr:
        tr.set_input("q")
        tr.step("search", type=StepType.TOOL_CALL, output="ok", latency_ms=5)
        tr._output = "ok"
    run = storage.list_runs()[0]
    steps = storage.get_steps(run.id)
    payload = run_to_otel_spans(run, steps)
    spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert len(spans) == 1
    assert spans[0]["name"] == "search"
    assert spans[0]["traceId"]


def test_jsonl_export() -> None:
    storage = InMemoryBackend()
    with Trace(agent_name="jsonl-bot", storage=storage, auto_check=False) as tr:
        tr.step("a", type=StepType.LLM, output="x")
        tr._output = "x"
    run = storage.list_runs()[0]
    steps = storage.get_steps(run.id)
    text = run_to_jsonl(run, steps, [])
    lines = [line for line in text.strip().splitlines() if line]
    assert len(lines) == 2
    assert '"record_type": "run"' in lines[0]
    assert '"record_type": "step"' in lines[1]


def test_ragas_bridge_requires_extra() -> None:
    from agent_eval.rag.ragas_bridge import compute_ragas_quality_metrics

    with pytest.raises(ImportError, match="agent-eval\\[rag\\]"):
        compute_ragas_quality_metrics(question="q", answer="a", contexts=["c"])


def test_view_render_summary() -> None:
    from agent_eval.cli.view import render_run_summary
    from agent_eval.core.models import Run, RunManifest, Step

    run = Run(
        id="abc12345-0000-0000-0000-000000000001",
        agent_name="demo",
        input="hi",
        output="ok",
        status=RunStatus.OK,
        timestamp=utc_now_iso(),
        duration_ms=10,
        manifest=RunManifest(),
    )
    steps = [
        Step(
            id="s1",
            run_id=run.id,
            step_index=0,
            name="answer",
            type=StepType.LLM,
            latency_ms=5,
        )
    ]
    summary = render_run_summary(run, steps)
    assert "demo" in summary
    assert "answer" in summary
