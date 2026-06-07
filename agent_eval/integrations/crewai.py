from __future__ import annotations

import time
from typing import Any

from agent_eval.core.models import StepType
from agent_eval.core.trace import Trace


class TracedCrew:
    """Wrapper for CrewAI Crew.kickoff with AgentEval capture."""

    def __init__(self, crew: Any, *, agent_name: str, auto_check: bool = True) -> None:
        self._crew = crew
        self._agent_name = agent_name
        self._auto_check = auto_check

    def kickoff(self, inputs: Any = None, **kwargs: Any) -> Any:
        with Trace(agent_name=self._agent_name, auto_check=self._auto_check) as tr:
            tr.set_input(inputs)
            started = time.perf_counter()
            result = self._crew.kickoff(inputs=inputs, **kwargs)
            latency = int((time.perf_counter() - started) * 1000)
            tr.step(
                "crew.kickoff",
                type=StepType.LLM,
                input=inputs,
                output=str(result),
                latency_ms=latency,
            )
            tr._output = str(result)
            return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._crew, name)


def trace_crew(crew: Any, *, agent_name: str, auto_check: bool = True) -> TracedCrew:
    return TracedCrew(crew, agent_name=agent_name, auto_check=auto_check)
