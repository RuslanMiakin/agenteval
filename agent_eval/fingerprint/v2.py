from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from agent_eval.core.models import Run, Score, Step, StepType, canonical_output_text


@dataclass
class RagFingerprint:
    chunks_retrieved: int = 0
    unique_source_count: int = 0
    source_id_hashes: list[str] = field(default_factory=list)
    context_token_count: int = 0
    top_k: int | None = None
    reranker_used: bool = False
    empty_retrieval: bool = False
    citation_count: int = 0
    grounded_span_ratio: float = 0.0
    retrieval_latency_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> RagFingerprint | None:
        if not data:
            return None
        return cls(
            chunks_retrieved=int(data.get("chunks_retrieved", 0)),
            unique_source_count=int(data.get("unique_source_count", 0)),
            source_id_hashes=list(data.get("source_id_hashes") or []),
            context_token_count=int(data.get("context_token_count", 0)),
            top_k=data.get("top_k"),
            reranker_used=bool(data.get("reranker_used", False)),
            empty_retrieval=bool(data.get("empty_retrieval", False)),
            citation_count=int(data.get("citation_count", 0)),
            grounded_span_ratio=float(data.get("grounded_span_ratio", 0.0)),
            retrieval_latency_ms=int(data.get("retrieval_latency_ms", 0)),
        )


@dataclass
class Fingerprint:
    behavior_signature: str = ""
    signature_algorithm: str = "sig_v1"
    tool_sequence: list[str] = field(default_factory=list)
    tool_frequency: dict[str, int] = field(default_factory=dict)
    tool_argument_patterns: dict[str, list[str]] = field(default_factory=dict)
    retrieval_count: int = 0
    reasoning_steps_count: int = 0
    error_patterns: list[str] = field(default_factory=list)
    rag: RagFingerprint | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.rag is None:
            data.pop("rag", None)
        else:
            data["rag"] = self.rag.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Fingerprint:
        rag = RagFingerprint.from_dict(data.get("rag"))
        return cls(
            behavior_signature=data.get("behavior_signature", ""),
            signature_algorithm=data.get("signature_algorithm", "sig_v1"),
            tool_sequence=list(data.get("tool_sequence") or []),
            tool_frequency=dict(data.get("tool_frequency") or {}),
            tool_argument_patterns={
                k: list(v) for k, v in (data.get("tool_argument_patterns") or {}).items()
            },
            retrieval_count=int(data.get("retrieval_count", 0)),
            reasoning_steps_count=int(data.get("reasoning_steps_count", 0)),
            error_patterns=list(data.get("error_patterns") or []),
            rag=rag,
        )


def extract_fingerprint(steps: list[Step], run: Run, *, mode: str = "agent") -> Fingerprint:
    sequence: list[str] = []
    frequency: dict[str, int] = {}
    arg_patterns: dict[str, list[str]] = {}
    retrieval_count = 0
    reasoning_steps_count = 0

    for step in steps:
        if step.type in {StepType.TOOL_CALL, StepType.RETRIEVAL, StepType.LLM}:
            sequence.append(step.name)
        if step.type == StepType.TOOL_CALL:
            frequency[step.name] = frequency.get(step.name, 0) + 1
            arg_patterns[step.name] = _argument_keys(step.input)
        if step.type == StepType.RETRIEVAL:
            retrieval_count += 1
            frequency[step.name] = frequency.get(step.name, 0) + 1
        if step.type == StepType.LLM:
            reasoning_steps_count += 1

    error_patterns: list[str] = []
    if run.error:
        error_patterns.append(_normalize_error(run.error))

    fp = Fingerprint(
        tool_sequence=sequence,
        tool_frequency=frequency,
        tool_argument_patterns=arg_patterns,
        retrieval_count=retrieval_count,
        reasoning_steps_count=reasoning_steps_count,
        error_patterns=error_patterns,
    )

    if mode == "rag":
        from agent_eval.rag.structural import extract_rag_fingerprint

        fp.rag = extract_rag_fingerprint(steps, run)
        fp.behavior_signature = compute_behavior_signature(fp, algorithm="sig_rag_v1")
        fp.signature_algorithm = "sig_rag_v1"
    else:
        fp.behavior_signature = compute_behavior_signature(fp, algorithm="sig_v1")
        fp.signature_algorithm = "sig_v1"
    return fp


def compute_behavior_signature(fingerprint: Fingerprint, algorithm: str = "sig_v1") -> str:
    payload: dict[str, Any] = {
        "algorithm": algorithm,
        "tool_sequence": fingerprint.tool_sequence,
        "tool_frequency": _sorted_dict(fingerprint.tool_frequency),
        "tool_argument_patterns": {
            k: fingerprint.tool_argument_patterns[k]
            for k in sorted(fingerprint.tool_argument_patterns)
        },
        "retrieval_count": fingerprint.retrieval_count,
        "reasoning_steps_count": fingerprint.reasoning_steps_count,
        "error_patterns": sorted(fingerprint.error_patterns),
    }
    if algorithm == "sig_rag_v1" and fingerprint.rag is not None:
        payload["rag"] = fingerprint.rag.to_dict()
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = __import__("hashlib").sha256(canonical.encode("utf-8")).hexdigest()
    return f"{algorithm}:sha256:{digest}"


def render_path(sequence: list[str]) -> str:
    if not sequence:
        return "(empty)"
    return " -> ".join(sequence)


def path_changed(baseline: Fingerprint, current: Fingerprint) -> bool:
    return baseline.tool_sequence != current.tool_sequence


def _argument_keys(value: Any) -> list[str]:
    if isinstance(value, dict):
        return sorted(str(k) for k in value.keys())
    return []


def _sorted_dict(data: dict[str, int]) -> dict[str, int]:
    return {k: data[k] for k in sorted(data)}


def _normalize_error(error: str) -> str:
    return re.sub(r"\s+", " ", error.strip())[:120]


def aggregate_scores(scores: list[Score]) -> dict[str, float]:
    result: dict[str, float] = {}
    for score in scores:
        if score.evaluator.startswith("metric:"):
            name = score.evaluator.removeprefix("metric:")
            value = score.metrics.get("score")
            if isinstance(value, (int, float)):
                result[name] = float(value)
        elif score.metrics.get("score") is not None:
            value = score.metrics["score"]
            if isinstance(value, (int, float)):
                result[score.evaluator] = float(value)
    return result


def output_changed(baseline_text: str, current_text: str) -> bool:
    return canonical_output_text(baseline_text) != canonical_output_text(current_text)
