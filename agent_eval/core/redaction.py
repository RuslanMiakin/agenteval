from __future__ import annotations

import re
from typing import Any

DEFAULT_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_-]{10,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._-]+"),
    re.compile(r"(?i)(api[_-]?key|secret|token)\s*[:=]\s*\S+"),
]


def redact_value(value: str, extra_patterns: list[re.Pattern[str]] | None = None) -> str:
    patterns = DEFAULT_PATTERNS + (extra_patterns or [])
    result = value
    for pattern in patterns:
        result = pattern.sub("[REDACTED]", result)
    return result


def redact_data(data: Any, extra_patterns: list[re.Pattern[str]] | None = None) -> Any:
    if data is None:
        return None
    if isinstance(data, str):
        return redact_value(data, extra_patterns)
    if isinstance(data, dict):
        return {k: redact_data(v, extra_patterns) for k, v in data.items()}
    if isinstance(data, list):
        return [redact_data(item, extra_patterns) for item in data]
    if isinstance(data, tuple):
        return [redact_data(item, extra_patterns) for item in data]
    return data
