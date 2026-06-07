from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from agent_eval.core.models import Run, Step, StepType, canonical_output_text
from agent_eval.fingerprint.v2 import RagFingerprint


def extract_rag_fingerprint(steps: list[Step], run: Run) -> RagFingerprint:
    chunks = 0
    sources: set[str] = set()
    source_hashes: list[str] = []
    context_tokens = 0
    top_k: int | None = None
    reranker_used = False
    retrieval_latency = 0
    chunk_order: list[str] = []

    for step in steps:
        if step.type != StepType.RETRIEVAL:
            continue
        meta = step.metadata or {}
        chunk_count = int(meta.get("chunk_count", _estimate_chunks(step.output)))
        chunks += chunk_count
        retrieval_latency += step.latency_ms

        for source_id in meta.get("source_ids") or _sources_from_output(step.output):
            sources.add(str(source_id))
            source_hashes.append(_hash_id(str(source_id)))
            chunk_order.append(_source_label(str(source_id)))

        context_tokens += int(meta.get("context_tokens", _estimate_tokens(step.output)))
        if meta.get("top_k") is not None:
            top_k = int(meta["top_k"])
        if meta.get("reranker"):
            reranker_used = True

    output_text = canonical_output_text(run.output)
    citation_count = _count_citations(output_text)
    grounded = _grounded_ratio(output_text, steps)

    return RagFingerprint(
        chunks_retrieved=chunks,
        unique_source_count=len(sources),
        source_id_hashes=sorted(set(source_hashes)),
        context_token_count=context_tokens,
        top_k=top_k,
        reranker_used=reranker_used,
        empty_retrieval=chunks == 0,
        citation_count=citation_count,
        grounded_span_ratio=grounded,
        retrieval_latency_ms=retrieval_latency,
    )


def diff_rag_metrics(
    baseline: RagFingerprint,
    current: RagFingerprint,
) -> dict[str, tuple[Any, Any]]:
    changes: dict[str, tuple[Any, Any]] = {}
    fields = [
        "chunks_retrieved",
        "unique_source_count",
        "context_token_count",
        "citation_count",
        "grounded_span_ratio",
        "empty_retrieval",
    ]
    for field in fields:
        old = getattr(baseline, field)
        new = getattr(current, field)
        if old != new:
            changes[field] = (old, new)
    return changes


def rag_regression(baseline: RagFingerprint, current: RagFingerprint) -> bool:
    if baseline.empty_retrieval is False and current.empty_retrieval is True:
        return True
    if baseline.chunks_retrieved > 0:
        drop = (baseline.chunks_retrieved - current.chunks_retrieved) / baseline.chunks_retrieved
        if drop > 0.5:
            return True
    if baseline.citation_count > 0 and current.citation_count == 0:
        return True
    if baseline.grounded_span_ratio - current.grounded_span_ratio > 0.20:
        return True
    baseline_sources = set(baseline.source_id_hashes)
    current_sources = set(current.source_id_hashes)
    if baseline_sources and not baseline_sources & current_sources:
        return True
    return False


def _estimate_chunks(output: Any) -> int:
    if isinstance(output, list):
        return len(output)
    if isinstance(output, dict):
        return len(output.get("chunks", [])) or 1
    return 1 if output else 0


def _estimate_tokens(output: Any) -> int:
    text = json.dumps(output, default=str) if not isinstance(output, str) else output
    return max(1, len(text) // 4)


def _sources_from_output(output: Any) -> list[str]:
    if isinstance(output, list):
        result = []
        for item in output:
            if isinstance(item, dict) and "source" in item:
                result.append(str(item["source"]))
            elif isinstance(item, str) and ":" in item:
                result.append(item.split(":", 1)[0])
        return result
    return []


def _hash_id(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:16]


def _source_label(source_id: str) -> str:
    return source_id.split("/")[-1].split(":")[0][:32]


def _count_citations(text: str) -> int:
    return len(re.findall(r"\[[^\]]+\]|\(\s*source\s*:\s*[^)]+\)", text, re.I))


def _grounded_ratio(output_text: str, steps: list[Step]) -> float:
    context_parts: list[str] = []
    for step in steps:
        if step.type == StepType.RETRIEVAL and step.output:
            context_parts.append(json.dumps(step.output, default=str))
    if not context_parts or not output_text:
        return 0.0
    context = " ".join(context_parts).lower()
    words = [w for w in re.findall(r"\w+", output_text.lower()) if len(w) > 4]
    if not words:
        return 0.0
    matched = sum(1 for w in words if w in context)
    return round(matched / len(words), 2)
