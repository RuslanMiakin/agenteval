from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class RunStatus(str, Enum):
    OK = "ok"
    ERROR = "error"
    TIMEOUT = "timeout"


class StepType(str, Enum):
    LLM = "llm"
    TOOL_CALL = "tool_call"
    RETRIEVAL = "retrieval"
    CUSTOM = "custom"


@dataclass
class PromptSource:
    file: str
    line: int
    variable: str | None = None
    preview: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> PromptSource | None:
        if not data:
            return None
        return cls(
            file=data["file"],
            line=int(data["line"]),
            variable=data.get("variable"),
            preview=data.get("preview"),
        )


@dataclass
class RunManifest:
    agent_eval_version: str = "0.1.0"
    git: dict[str, Any] | None = None
    prompt_hash: str | None = None
    prompt_source: PromptSource | None = None
    model: str | None = None
    rag_config: dict[str, Any] | None = None
    python_version: str | None = None
    platform: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"agent_eval_version": self.agent_eval_version}
        if self.git is not None:
            data["git"] = self.git
        if self.prompt_hash is not None:
            data["prompt_hash"] = self.prompt_hash
        if self.prompt_source is not None:
            data["prompt_source"] = self.prompt_source.to_dict()
        if self.model is not None:
            data["model"] = self.model
        if self.rag_config is not None:
            data["rag_config"] = self.rag_config
        if self.python_version is not None:
            data["python_version"] = self.python_version
        if self.platform is not None:
            data["platform"] = self.platform
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> RunManifest:
        if not data:
            return cls()
        return cls(
            agent_eval_version=data.get("agent_eval_version", "0.1.0"),
            git=data.get("git"),
            prompt_hash=data.get("prompt_hash"),
            prompt_source=PromptSource.from_dict(data.get("prompt_source")),
            model=data.get("model"),
            rag_config=dict(data["rag_config"]) if data.get("rag_config") else None,
            python_version=data.get("python_version"),
            platform=data.get("platform"),
        )


@dataclass
class Step:
    id: str
    run_id: str
    step_index: int
    name: str
    type: StepType
    input: Any = None
    output: Any = None
    latency_ms: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "run_id": self.run_id,
            "step_index": self.step_index,
            "name": self.name,
            "type": self.type.value,
            "input": self.input,
            "output": self.output,
            "latency_ms": self.latency_ms,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Step:
        return cls(
            id=data["id"],
            run_id=data["run_id"],
            step_index=data["step_index"],
            name=data["name"],
            type=StepType(data["type"]),
            input=data.get("input"),
            output=data.get("output"),
            latency_ms=int(data.get("latency_ms", 0)),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class Score:
    run_id: str
    evaluator: str
    metrics: dict[str, Any]
    evaluated_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Score:
        return cls(
            run_id=data["run_id"],
            evaluator=data["evaluator"],
            metrics=dict(data["metrics"]),
            evaluated_at=data["evaluated_at"],
        )


@dataclass
class Run:
    id: str
    timestamp: str
    agent_name: str
    status: RunStatus
    input: Any
    output: Any
    manifest: RunManifest
    duration_ms: int
    error: str | None = None
    tags: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "timestamp": self.timestamp,
            "agent_name": self.agent_name,
            "status": self.status.value,
            "input": self.input,
            "output": self.output,
            "error": self.error,
            "manifest": self.manifest.to_dict(),
            "tags": self.tags,
            "duration_ms": self.duration_ms,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Run:
        return cls(
            id=data["id"],
            timestamp=data["timestamp"],
            agent_name=data["agent_name"],
            status=RunStatus(data["status"]),
            input=data.get("input"),
            output=data.get("output"),
            error=data.get("error"),
            manifest=RunManifest.from_dict(data.get("manifest")),
            tags=dict(data.get("tags") or {}),
            duration_ms=int(data.get("duration_ms", 0)),
        )


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def canonical_output_text(output: Any) -> str:
    if output is None:
        return ""
    if isinstance(output, str):
        return output
    return json.dumps(output, ensure_ascii=False, sort_keys=True, default=str)
