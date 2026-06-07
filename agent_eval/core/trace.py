from __future__ import annotations

import functools
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from agent_eval.config import ensure_agent_eval_dir, resolve_db_path
from agent_eval.core.manifest import build_manifest
from agent_eval.core.models import PromptSource, Run, RunStatus, Score, Step, StepType, utc_now_iso
from agent_eval.core.redaction import redact_data
from agent_eval.storage.base import StorageBackend

F = TypeVar("F", bound=Callable[..., Any])


class Trace:
    def __init__(
        self,
        agent_name: str,
        *,
        tags: dict[str, Any] | None = None,
        storage: StorageBackend | None = None,
        db_path: Path | None = None,
        auto_check: bool = True,
    ) -> None:
        self.agent_name = agent_name
        self.tags = dict(tags or {})
        if storage is not None:
            self._storage = storage
        elif db_path is not None:
            from agent_eval.storage.sqlite import SQLiteBackend

            self._storage = SQLiteBackend(resolve_db_path(db_path))
        else:
            from agent_eval.storage.sqlite import SQLiteBackend

            self._storage = SQLiteBackend(resolve_db_path(None))
        self.auto_check = auto_check
        self._run_id = str(uuid.uuid4())
        self._started = time.perf_counter()
        self._started_at = utc_now_iso()
        self._steps: list[Step] = []
        self._scores: list[Score] = []
        self._prompt: str | None = None
        self._prompt_source: PromptSource | None = None
        self._model: str | None = None
        self._rag_config: dict[str, Any] | None = None
        self._input: Any = None
        self._output: Any = None
        self._error: str | None = None
        self._status = RunStatus.OK

    def set_prompt(
        self,
        text: str,
        *,
        source: PromptSource | None = None,
    ) -> None:
        self._prompt = text
        if source is not None:
            self._prompt_source = source

    def set_model(self, name: str) -> None:
        self._model = name

    def set_rag_config(self, **config: Any) -> None:
        self._rag_config = dict(config)

    def set_input(self, value: Any) -> None:
        self._input = value

    def step(
        self,
        name: str,
        *,
        type: StepType | str = StepType.CUSTOM,
        input: Any = None,
        output: Any = None,
        latency_ms: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        step_type = StepType(type) if isinstance(type, str) else type
        self._steps.append(
            Step(
                id=str(uuid.uuid4()),
                run_id=self._run_id,
                step_index=len(self._steps),
                name=name,
                type=step_type,
                input=redact_data(input),
                output=redact_data(output),
                latency_ms=latency_ms,
                metadata=dict(metadata or {}),
            )
        )

    def score(self, name: str, value: float) -> None:
        self._scores.append(
            Score(
                run_id=self._run_id,
                evaluator=f"metric:{name}",
                metrics={"score": value},
                evaluated_at=utc_now_iso(),
            )
        )

    def evaluate(self, name: str, **kwargs: Any) -> dict[str, Any]:
        from agent_eval.core.evaluator import run_evaluator

        run = self._build_run()
        metrics = run_evaluator(name, run, **kwargs)
        self._scores.append(
            Score(
                run_id=self._run_id,
                evaluator=name,
                metrics=metrics,
                evaluated_at=utc_now_iso(),
            )
        )
        return metrics

    def _build_run(self) -> Run:
        duration_ms = int((time.perf_counter() - self._started) * 1000)
        manifest = build_manifest(
            prompt=self._prompt,
            prompt_source=self._prompt_source,
            model=self._model,
            rag_config=self._rag_config,
        )
        return Run(
            id=self._run_id,
            timestamp=self._started_at,
            agent_name=self.agent_name,
            status=self._status,
            input=redact_data(self._input),
            output=redact_data(self._output),
            error=self._error,
            manifest=manifest,
            tags=self.tags,
            duration_ms=duration_ms,
        )

    def save(self) -> Run:
        ensure_agent_eval_dir()
        run = self._build_run()
        self._storage.save_run(run, self._steps, self._scores)
        return run

    def _maybe_auto_check(self, run: Run) -> None:
        if not self.auto_check:
            return
        try:
            from agent_eval.check.verdict import run_check

            result = run_check(agent_name=self.agent_name, run_id=run.id, emit=False)
        except FileNotFoundError:
            return
        if result.broken and result.report_text:
            print(result.report_text, file=sys.stderr)

    def __enter__(self) -> Trace:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc is not None:
            self._status = RunStatus.ERROR
            self._error = str(exc)
        run = self.save()
        self._maybe_auto_check(run)
        return False


def trace_decorator(
    *,
    agent_name: str | None = None,
    tags: dict[str, Any] | None = None,
    prompt: str | None = None,
    prompt_variable: str | None = None,
) -> Callable[[F], F]:
    def decorator(fn: F) -> F:
        name = agent_name or fn.__name__

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            from agent_eval.core.manifest import prompt_source_from_caller

            captured_prompt = prompt
            prompt_source = None
            if prompt_variable and captured_prompt is None:
                captured_prompt = fn.__globals__.get(prompt_variable)
            if isinstance(captured_prompt, str):
                var = prompt_variable or "prompt"
                prompt_source = prompt_source_from_caller(var, captured_prompt)

            with Trace(agent_name=name, tags=tags) as tr:
                if captured_prompt is not None:
                    tr.set_prompt(str(captured_prompt), source=prompt_source)
                if args:
                    tr.set_input(args[0] if len(args) == 1 else {"args": args, "kwargs": kwargs})
                elif "input" in kwargs:
                    tr.set_input(kwargs["input"])
                else:
                    tr.set_input({"args": args, "kwargs": kwargs})
                try:
                    result = fn(*args, **kwargs)
                except Exception:
                    raise
                tr._output = result
                return result

        return wrapper  # type: ignore[return-value]

    return decorator


def trace(fn: F | None = None, **kwargs: Any) -> F | Callable[[F], F]:
    if fn is not None:
        return trace_decorator(**kwargs)(fn)
    return trace_decorator(**kwargs)
