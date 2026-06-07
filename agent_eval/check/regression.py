from __future__ import annotations

from agent_eval.core.models import Run, RunStatus
from agent_eval.fingerprint.v2 import Fingerprint


def detect_error_drift(
    baseline_fp: Fingerprint,
    current_fp: Fingerprint,
    run: Run,
) -> tuple[bool, list[str]]:
    """True when the run introduces error patterns not present in the baseline."""

    baseline_errors = set(baseline_fp.error_patterns)
    current_errors = set(current_fp.error_patterns)
    new_errors = sorted(current_errors - baseline_errors)

    if new_errors:
        return True, new_errors

    if run.status == RunStatus.ERROR and not baseline_errors:
        message = (run.error or "agent run failed").strip()
        return True, [message[:120]]

    return False, []


def efficiency_degraded(impact: dict[str, float | str], *, threshold_pct: float = -1.0) -> bool:
    """True when efficiency or quality softened without hard regression."""

    pct = impact.get("tool_efficiency_pct")
    if pct is not None and float(pct) < threshold_pct:
        return True
    if impact.get("quality_soft_drop"):
        return True
    return False
