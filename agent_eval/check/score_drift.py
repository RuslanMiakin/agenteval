from __future__ import annotations

import os

from agent_eval.settings import load_settings

_cached_threshold: float | None = None


def score_drift_threshold() -> float:
    global _cached_threshold
    if _cached_threshold is not None:
        return _cached_threshold

    if "AGENT_EVAL_SCORE_DRIFT" in os.environ:
        raw = os.environ["AGENT_EVAL_SCORE_DRIFT"]
        try:
            _cached_threshold = max(0.0, float(raw))
            return _cached_threshold
        except ValueError:
            pass

    _cached_threshold = load_settings().score_drift_threshold
    return _cached_threshold


def reset_score_drift_cache() -> None:
    global _cached_threshold
    _cached_threshold = None


def score_regressed(baseline: float, current: float, *, threshold: float | None = None) -> bool:
    limit = score_drift_threshold() if threshold is None else threshold
    return baseline - current > limit
