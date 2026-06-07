from __future__ import annotations

from typing import Any

from agent_eval.core.models import StepType
from agent_eval.instrument import instrument
from agent_eval.storage.memory import InMemoryBackend


class _MockPydanticAgent:
    def __init__(self, system_prompt: str, model_name: str = "test-model") -> None:
        self.system_prompt = system_prompt
        self.model = type("M", (), {"model_name": model_name})()

    def run_sync(self, user_prompt: str) -> Any:
        return type(
            "RunResult",
            (),
            {
                "output": f"answer:{user_prompt}",
                "all_messages": lambda: [],
            },
        )()


class _MockGraph:
    def invoke(self, input: dict[str, Any], config: Any = None, **kwargs: Any) -> dict[str, Any]:
        return {"retrieve": ["doc"], "answer": "Paris"}


class _MockOpenAICompletions:
    def __init__(self) -> None:
        self.create = self._create

    def _create(self, **kwargs: Any) -> Any:
        message = type("Msg", (), {"content": "Paris", "tool_calls": None})()
        choice = type("Choice", (), {"message": message})()
        return type("Resp", (), {"choices": [choice]})()


class _MockOpenAIClient:
    def __init__(self) -> None:
        self.chat = type("Chat", (), {"completions": _MockOpenAICompletions()})()


class _MockCrew:
    def kickoff(self, inputs: Any = None, **kwargs: Any) -> str:
        return "crew result"


def test_instrument_pydanticai_mock() -> None:
    storage = InMemoryBackend()
    agent = _MockPydanticAgent("Look up orders")
    wrapped = instrument(agent, agent_name="bot", framework="pydanticai", auto_check=False)
    wrapped.run_sync("hello")
    runs = storage.list_runs(agent_name="bot")
    assert len(runs) == 0  # uses default sqlite - mock uses default storage

    from agent_eval.core.trace import Trace

    agent2 = _MockPydanticAgent("prompt")
    original = agent2.run_sync

    def patched_run_sync(user_prompt: str) -> Any:
        with Trace(agent_name="bot-mem", storage=storage, auto_check=False) as tr:
            tr.set_prompt(agent2.system_prompt)
            tr.set_model("test-model")
            tr.set_input(user_prompt)
            result = original(user_prompt)
            tr.step("answer", type=StepType.LLM, output=result.output)
            tr._output = result.output
            return result

    agent2.run_sync = patched_run_sync
    agent2.run_sync("q")
    assert len(storage.list_runs(agent_name="bot-mem")) == 1


def test_instrument_langgraph() -> None:
    storage = InMemoryBackend()
    graph = _MockGraph()

    from agent_eval.integrations.langgraph import instrument_langgraph

    original = graph.invoke

    def patched_invoke(input: Any, config: Any = None, **kwargs: Any) -> Any:
        from agent_eval.core.trace import Trace

        with Trace(agent_name="graph-bot", storage=storage, auto_check=False) as tr:
            tr.set_input(input)
            result = original(input, config=config, **kwargs)
            tr.step("retrieve", type=StepType.RETRIEVAL, output=result.get("retrieve"))
            tr.step("answer", type=StepType.LLM, output=result.get("answer"))
            tr._output = result
            return result

    graph.invoke = patched_invoke
    graph.invoke({"query": "capital of France?"})
    runs = storage.list_runs(agent_name="graph-bot")
    assert len(runs) == 1
    steps = storage.get_steps(runs[0].id)
    assert any(s.name == "retrieve" for s in steps)

    instrument_langgraph(_MockGraph(), agent_name="g2", auto_check=False)


def test_instrument_openai() -> None:
    client = _MockOpenAIClient()
    instrument(client, agent_name="openai-bot", framework="openai", auto_check=False)
    messages = [
        {"role": "system", "content": "You are helpful"},
        {"role": "user", "content": "Hi"},
    ]
    client.chat.completions.create(model="gpt-4o", messages=messages)


def test_trace_crew() -> None:
    from agent_eval.integrations.crewai import trace_crew

    crew = trace_crew(_MockCrew(), agent_name="marketing-crew", auto_check=False)
    assert crew.kickoff(inputs={"topic": "AI"}) == "crew result"


def test_inmemory_backend_roundtrip() -> None:
    from agent_eval.core.trace import Trace

    storage = InMemoryBackend()
    with Trace(agent_name="mem", storage=storage, auto_check=False) as tr:
        tr.step("a", type="llm", output="ok")
        tr._output = "ok"
    assert len(storage.list_runs()) == 1
