from __future__ import annotations

from agent_eval.core.models import Run, Score, Step


class InMemoryBackend:
    """In-memory storage for tests and ephemeral CI runs."""

    def __init__(self) -> None:
        self.runs: dict[str, Run] = {}
        self.steps: dict[str, list[Step]] = {}
        self.scores: dict[str, list[Score]] = {}

    def save_run(self, run: Run, steps: list[Step], scores: list[Score]) -> None:
        self.runs[run.id] = run
        self.steps[run.id] = list(steps)
        self.scores[run.id] = list(scores)

    def get_run(self, run_id: str) -> Run | None:
        return self.runs.get(run_id)

    def list_runs(self, *, agent_name: str | None = None, limit: int = 100) -> list[Run]:
        runs = list(self.runs.values())
        if agent_name:
            runs = [r for r in runs if r.agent_name == agent_name]
        runs.sort(key=lambda r: r.timestamp, reverse=True)
        return runs[:limit]

    def get_steps(self, run_id: str) -> list[Step]:
        return list(self.steps.get(run_id, []))

    def get_scores(self, run_id: str) -> list[Score]:
        return list(self.scores.get(run_id, []))

    def clear(self) -> None:
        self.runs.clear()
        self.steps.clear()
        self.scores.clear()
