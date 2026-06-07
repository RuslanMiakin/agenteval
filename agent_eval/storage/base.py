from __future__ import annotations

from typing import Protocol

from agent_eval.core.models import Run, Score, Step


class StorageBackend(Protocol):
    def save_run(self, run: Run, steps: list[Step], scores: list[Score]) -> None: ...

    def get_run(self, run_id: str) -> Run | None: ...

    def list_runs(self, *, agent_name: str | None = None, limit: int = 100) -> list[Run]: ...

    def get_steps(self, run_id: str) -> list[Step]: ...

    def get_scores(self, run_id: str) -> list[Score]: ...
