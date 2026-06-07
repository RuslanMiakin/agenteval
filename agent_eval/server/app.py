from __future__ import annotations

from pathlib import Path
from typing import Any

from agent_eval.baseline.create import get_baseline
from agent_eval.baseline.versions import list_history
from agent_eval.check.verdict import run_check, run_explain
from agent_eval.config import resolve_baseline_path, resolve_db_path
from agent_eval.diff.engine import compare_run_to_baseline
from agent_eval.storage.base import StorageBackend
from agent_eval.storage.sqlite import SQLiteBackend


def _api_text_payload(result: Any) -> dict[str, Any]:
    comparison = result.comparison
    verdict = comparison.verdict if comparison else ("FAIL" if result.broken else "OK")
    return {
        "broken": result.broken,
        "warned": comparison.warned if comparison else False,
        "verdict": verdict,
        "report": result.report_text,
    }


def create_app(
    *,
    storage: StorageBackend | None = None,
    baseline_path: Path | None = None,
) -> Any:
    """Create a read-only FastAPI app for browsing runs and baselines."""

    try:
        from fastapi import FastAPI, HTTPException
    except ImportError as exc:
        raise ImportError("Read-only server requires: pip install agent-eval[server]") from exc

    backend = storage or SQLiteBackend(resolve_db_path())
    baseline_file = resolve_baseline_path(baseline_path)

    app = FastAPI(
        title="AgentEval",
        description="Read-only API for captured agent runs and baselines.",
        version="0.4.1",
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/runs")
    def list_runs(agent: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        runs = backend.list_runs(agent_name=agent, limit=min(limit, 100))
        return [run.to_dict() for run in runs]

    @app.get("/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        run = backend.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
        steps = backend.get_steps(run_id)
        scores = backend.get_scores(run_id)
        return {
            "run": run.to_dict(),
            "steps": [step.to_dict() for step in steps],
            "scores": [score.to_dict() for score in scores],
        }

    @app.get("/baseline")
    def get_active_baseline() -> dict[str, Any]:
        try:
            baseline = get_baseline(baseline_file)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return baseline.to_dict()

    @app.get("/baseline/history")
    def baseline_history(agent: str | None = None) -> list[dict[str, Any]]:
        entries = list_history(agent_name=agent)
        return [
            {
                "version": entry.version,
                "active": entry.active,
                "agent_name": entry.baseline.agent_name,
                "created_at": entry.baseline.created_at,
                "path": str(entry.path),
            }
            for entry in entries
        ]

    @app.get("/check")
    def check(agent: str | None = None, format: str = "text") -> dict[str, Any]:
        try:
            result = run_check(
                agent_name=agent,
                baseline_path=baseline_file,
                emit=False,
                as_json=format == "json",
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if format == "json":
            return result.json_payload
        return _api_text_payload(result)

    @app.get("/explain")
    def explain(
        agent: str | None = None,
        run: str | None = None,
        format: str = "text",
    ) -> dict[str, Any]:
        try:
            result = run_explain(
                agent_name=agent,
                run_id=run,
                baseline_path=baseline_file,
                emit=False,
                as_json=format == "json",
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if format == "json":
            return result.json_payload
        return _api_text_payload(result)

    @app.get("/runs/{run_id}/compare")
    def compare_run(run_id: str) -> dict[str, Any]:
        try:
            baseline = get_baseline(baseline_file)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        run = backend.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
        steps = backend.get_steps(run_id)
        scores = backend.get_scores(run_id)
        comparison = compare_run_to_baseline(baseline, run, steps, scores)
        from dataclasses import asdict

        return {
            "broken": comparison.broken,
            "verdict": comparison.verdict,
            "expected_path": comparison.expected_path,
            "actual_path": comparison.actual_path,
            "impact": comparison.impact,
            "root_cause": asdict(comparison.root_cause),
        }

    return app
