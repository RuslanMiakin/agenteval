from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent_eval.core.models import Run, RunManifest, Step, canonical_output_text
from agent_eval.core.models import Score as RunScore
from agent_eval.fingerprint.v2 import Fingerprint, aggregate_scores, extract_fingerprint


@dataclass
class BaselineCase:
    name: str
    input: Any
    output_text: str
    fingerprint: Fingerprint
    scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "input": self.input,
            "output_text": self.output_text,
            "fingerprint": self.fingerprint.to_dict(),
            "scores": self.scores,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BaselineCase:
        return cls(
            name=data["name"],
            input=data.get("input"),
            output_text=data.get("output_text", ""),
            fingerprint=Fingerprint.from_dict(data.get("fingerprint") or {}),
            scores={k: float(v) for k, v in (data.get("scores") or {}).items()},
        )


@dataclass
class Baseline:
    version: int
    mode: str
    agent_name: str
    created_at: str
    source_run_id: str
    manifest: RunManifest
    cases: list[BaselineCase]
    aggregate_fingerprint: Fingerprint | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "version": self.version,
            "mode": self.mode,
            "agent_name": self.agent_name,
            "created_at": self.created_at,
            "source_run_id": self.source_run_id,
            "manifest": self.manifest.to_dict(),
            "cases": [case.to_dict() for case in self.cases],
        }
        if self.aggregate_fingerprint is not None:
            data["aggregate_fingerprint"] = self.aggregate_fingerprint.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Baseline:
        aggregate = data.get("aggregate_fingerprint")
        return cls(
            version=int(data.get("version", 2)),
            mode=data.get("mode", "agent"),
            agent_name=data["agent_name"],
            created_at=data["created_at"],
            source_run_id=data["source_run_id"],
            manifest=RunManifest.from_dict(data.get("manifest")),
            cases=[BaselineCase.from_dict(item) for item in data.get("cases") or []],
            aggregate_fingerprint=Fingerprint.from_dict(aggregate) if aggregate else None,
        )


def load_baseline(path: Path) -> Baseline:
    data = json.loads(path.read_text(encoding="utf-8"))
    return Baseline.from_dict(data)


def save_baseline(baseline: Baseline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(baseline.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def build_baseline_from_run(
    run: Run,
    steps: list[Step],
    scores: list[RunScore],
    *,
    mode: str = "agent",
    case_name: str = "default",
) -> Baseline:
    fingerprint = extract_fingerprint(steps, run, mode=mode)
    case = BaselineCase(
        name=case_name,
        input=run.input,
        output_text=canonical_output_text(run.output),
        fingerprint=fingerprint,
        scores=aggregate_scores(scores),
    )
    return Baseline(
        version=2,
        mode=mode,
        agent_name=run.agent_name,
        created_at=run.timestamp,
        source_run_id=run.id,
        manifest=run.manifest,
        cases=[case],
        aggregate_fingerprint=fingerprint,
    )
