from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from agent_eval.config import CONFIG_FILE

DEFAULT_SCORE_DRIFT = 0.05

_SECTION = re.compile(r"^\[([^\]]+)\]$")
_PAIR = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$")


@dataclass
class AgentEvalSettings:
    score_drift_threshold: float = DEFAULT_SCORE_DRIFT
    judge_model: str | None = None
    judge_api_key: str | None = None
    judge_base_url: str | None = None


def load_settings(path: Path | None = None) -> AgentEvalSettings:
    config_path = path or CONFIG_FILE
    file_values = _read_toml(config_path)
    check = file_values.get("check", {})
    judge = file_values.get("judge", {})
    threshold = DEFAULT_SCORE_DRIFT
    if "score_drift_threshold" in check:
        try:
            threshold = max(0.0, float(check["score_drift_threshold"]))
        except ValueError:
            threshold = DEFAULT_SCORE_DRIFT
    return AgentEvalSettings(
        score_drift_threshold=threshold,
        judge_model=judge.get("model") or None,
        judge_api_key=judge.get("api_key") or None,
        judge_base_url=judge.get("base_url") or None,
    )


def default_config_text() -> str:
    return (
        "# AgentEval project config\n"
        "[check]\n"
        f"score_drift_threshold = {DEFAULT_SCORE_DRIFT}\n"
        "\n"
        "# Optional LLM judge (used with --with-judge on check/explain)\n"
        "# [judge]\n"
        "# model = gpt-4o-mini\n"
        "# api_key = sk-...  # or set AGENT_EVAL_JUDGE_API_KEY / OPENAI_API_KEY\n"
        "# base_url = https://api.openai.com/v1\n"
    )


def ensure_config_file(path: Path | None = None) -> Path:
    config_path = path or CONFIG_FILE
    config_path.parent.mkdir(parents=True, exist_ok=True)
    if not config_path.exists():
        config_path.write_text(default_config_text(), encoding="utf-8")
    return config_path


def _read_toml(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    sections: dict[str, dict[str, str]] = {}
    current: str | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        section_match = _SECTION.match(line)
        if section_match:
            current = section_match.group(1)
            sections.setdefault(current, {})
            continue
        pair_match = _PAIR.match(line)
        if pair_match and current:
            key, value = pair_match.group(1), pair_match.group(2).strip()
            if (value.startswith('"') and value.endswith('"')) or (
                value.startswith("'") and value.endswith("'")
            ):
                value = value[1:-1]
            sections[current][key] = value
    return sections
