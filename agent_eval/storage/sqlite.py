from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from agent_eval.config import ensure_agent_eval_dir
from agent_eval.core.models import Run, Score, Step


class SQLiteBackend:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def _connect(self) -> sqlite3.Connection:
        ensure_agent_eval_dir(self.db_path.parent)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                agent_name TEXT NOT NULL,
                status TEXT NOT NULL,
                input_json TEXT,
                output_json TEXT,
                error TEXT,
                manifest_json TEXT NOT NULL,
                tags_json TEXT NOT NULL,
                duration_ms INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS steps (
                id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                step_index INTEGER NOT NULL,
                name TEXT NOT NULL,
                type TEXT NOT NULL,
                input_json TEXT,
                output_json TEXT,
                latency_ms INTEGER NOT NULL,
                metadata_json TEXT NOT NULL,
                FOREIGN KEY (run_id) REFERENCES runs(id)
            );
            CREATE TABLE IF NOT EXISTS scores (
                run_id TEXT NOT NULL,
                evaluator TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                evaluated_at TEXT NOT NULL,
                FOREIGN KEY (run_id) REFERENCES runs(id)
            );
            CREATE INDEX IF NOT EXISTS idx_runs_agent_time ON runs(agent_name, timestamp DESC);
            """
        )

    def save_run(self, run: Run, steps: list[Step], scores: list[Score]) -> None:
        with self._connect() as conn:
            self._init_schema(conn)
            conn.execute(
                """
                INSERT OR REPLACE INTO runs
                (id, timestamp, agent_name, status, input_json, output_json, error,
                 manifest_json, tags_json, duration_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.id,
                    run.timestamp,
                    run.agent_name,
                    run.status.value,
                    json.dumps(run.input, default=str),
                    json.dumps(run.output, default=str),
                    run.error,
                    json.dumps(run.manifest.to_dict()),
                    json.dumps(run.tags),
                    run.duration_ms,
                ),
            )
            conn.execute("DELETE FROM steps WHERE run_id = ?", (run.id,))
            for step in steps:
                conn.execute(
                    """
                    INSERT INTO steps
                    (id, run_id, step_index, name, type, input_json, output_json,
                     latency_ms, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        step.id,
                        step.run_id,
                        step.step_index,
                        step.name,
                        step.type.value,
                        json.dumps(step.input, default=str),
                        json.dumps(step.output, default=str),
                        step.latency_ms,
                        json.dumps(step.metadata),
                    ),
                )
            conn.execute("DELETE FROM scores WHERE run_id = ?", (run.id,))
            for score in scores:
                conn.execute(
                    """
                    INSERT INTO scores (run_id, evaluator, metrics_json, evaluated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        score.run_id,
                        score.evaluator,
                        json.dumps(score.metrics),
                        score.evaluated_at,
                    ),
                )
            conn.commit()

    def get_run(self, run_id: str) -> Run | None:
        with self._connect() as conn:
            self._init_schema(conn)
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
            if row is None:
                return None
            return self._row_to_run(row)

    def list_runs(self, *, agent_name: str | None = None, limit: int = 100) -> list[Run]:
        with self._connect() as conn:
            self._init_schema(conn)
            if agent_name:
                rows = conn.execute(
                    """
                    SELECT * FROM runs WHERE agent_name = ?
                    ORDER BY timestamp DESC, rowid DESC LIMIT ?
                    """,
                    (agent_name, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM runs ORDER BY timestamp DESC, rowid DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [self._row_to_run(row) for row in rows]

    def get_steps(self, run_id: str) -> list[Step]:
        with self._connect() as conn:
            self._init_schema(conn)
            rows = conn.execute(
                "SELECT * FROM steps WHERE run_id = ? ORDER BY step_index",
                (run_id,),
            ).fetchall()
            return [self._row_to_step(row) for row in rows]

    def get_scores(self, run_id: str) -> list[Score]:
        with self._connect() as conn:
            self._init_schema(conn)
            rows = conn.execute(
                "SELECT * FROM scores WHERE run_id = ?",
                (run_id,),
            ).fetchall()
            return [self._row_to_score(row) for row in rows]

    def _row_to_run(self, row: sqlite3.Row) -> Run:
        data = {
            "id": row["id"],
            "timestamp": row["timestamp"],
            "agent_name": row["agent_name"],
            "status": row["status"],
            "input": json.loads(row["input_json"]) if row["input_json"] else None,
            "output": json.loads(row["output_json"]) if row["output_json"] else None,
            "error": row["error"],
            "manifest": json.loads(row["manifest_json"]),
            "tags": json.loads(row["tags_json"]),
            "duration_ms": row["duration_ms"],
        }
        return Run.from_dict(data)

    def _row_to_step(self, row: sqlite3.Row) -> Step:
        return Step.from_dict(
            {
                "id": row["id"],
                "run_id": row["run_id"],
                "step_index": row["step_index"],
                "name": row["name"],
                "type": row["type"],
                "input": json.loads(row["input_json"]) if row["input_json"] else None,
                "output": json.loads(row["output_json"]) if row["output_json"] else None,
                "latency_ms": row["latency_ms"],
                "metadata": json.loads(row["metadata_json"]),
            }
        )

    def _row_to_score(self, row: sqlite3.Row) -> Score:
        return Score.from_dict(
            {
                "run_id": row["run_id"],
                "evaluator": row["evaluator"],
                "metrics": json.loads(row["metrics_json"]),
                "evaluated_at": row["evaluated_at"],
            }
        )
