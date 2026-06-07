from __future__ import annotations

import hashlib
import json
from typing import Any

from agent_eval.core.models import Run, Step


def run_to_otel_spans(run: Run, steps: list[Step]) -> dict[str, Any]:
    """Export a run as simplified OpenTelemetry JSON (read-only, no SDK required)."""

    trace_id = _otel_id(run.id, size=32)
    spans: list[dict[str, Any]] = []
    start_ns = _iso_to_ns(run.timestamp)

    for step in steps:
        span_id = _otel_id(step.id, size=16)
        step_start = start_ns + step.step_index * 1_000_000
        spans.append(
            {
                "traceId": trace_id,
                "spanId": span_id,
                "parentSpanId": trace_id[:16] if step.step_index else None,
                "name": step.name,
                "kind": _step_kind(step.type.value),
                "startTimeUnixNano": str(step_start),
                "endTimeUnixNano": str(step_start + step.latency_ms * 1_000_000),
                "attributes": [
                    {"key": "agent_eval.step.type", "value": {"stringValue": step.type.value}},
                    {"key": "agent_eval.agent_name", "value": {"stringValue": run.agent_name}},
                ],
                "status": {"code": 1 if run.status.value == "ok" else 2},
            }
        )

    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"stringValue": "agent-eval"}},
                        {"key": "agent.name", "value": {"stringValue": run.agent_name}},
                    ]
                },
                "scopeSpans": [
                    {
                        "scope": {"name": "agent_eval", "version": _package_version()},
                        "spans": spans,
                    }
                ],
            }
        ]
    }


def run_to_jsonl(run: Run, steps: list[Step], scores: list[Any]) -> str:
    lines = [
        json.dumps({"record_type": "run", **run.to_dict()}, ensure_ascii=False),
    ]
    for step in steps:
        lines.append(json.dumps({"record_type": "step", **step.to_dict()}, ensure_ascii=False))
    for score in scores:
        lines.append(json.dumps({"record_type": "score", **score.to_dict()}, ensure_ascii=False))
    return "\n".join(lines) + "\n"


def _otel_id(seed: str, *, size: int) -> str:
    digest = hashlib.sha256(seed.encode()).hexdigest()
    return digest[:size]


def _step_kind(step_type: str) -> int:
    mapping = {"llm": 1, "tool_call": 1, "retrieval": 1, "custom": 1}
    return mapping.get(step_type, 1)


def _package_version() -> str:
    from agent_eval._version import __version__

    return __version__


def _iso_to_ns(iso: str) -> int:
    from datetime import datetime

    normalized = iso.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalized)
        return int(dt.timestamp() * 1_000_000_000)
    except ValueError:
        return 0
