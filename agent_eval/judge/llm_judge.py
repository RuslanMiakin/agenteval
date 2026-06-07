from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any

from agent_eval.core.models import Run, Step, canonical_output_text
from agent_eval.rag.ragas_bridge import extract_rag_contexts

_JUDGE_SYSTEM = (
    "You are an independent reviewer for AI agent responses. "
    "Given the user input, tool/retrieval context, behavior path, and final answer, "
    "rate answer quality. Reply with JSON only: "
    '{"score": 1-10, "summary": "one sentence", "issues": ["optional strings"]}'
)


@dataclass
class JudgeResult:
    score: float
    summary: str
    issues: list[str]
    model: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "summary": self.summary,
            "issues": self.issues,
            "model": self.model,
            "informational": True,
        }


class JudgeError(Exception):
    pass


def resolve_judge_api_key(*, config_api_key: str | None = None) -> str | None:
    env_key = os.environ.get("AGENT_EVAL_JUDGE_API_KEY")
    if env_key:
        return env_key
    if config_api_key:
        return config_api_key
    return os.environ.get("OPENAI_API_KEY")


def resolve_judge_model(*, config_model: str | None = None) -> str | None:
    env_model = os.environ.get("AGENT_EVAL_JUDGE_MODEL")
    if env_model:
        return env_model
    return config_model


def evaluate_run(
    run: Run,
    steps: list[Step],
    *,
    model: str,
    api_key: str,
    base_url: str | None = None,
    client: Any | None = None,
) -> JudgeResult:
    """Run a secondary LLM review pass on a captured agent run."""

    if client is None:
        client = _create_openai_client(api_key=api_key, base_url=base_url)

    user_prompt = _build_user_prompt(run, steps)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _JUDGE_SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    raw_text = response.choices[0].message.content or ""
    parsed = _parse_judge_json(raw_text)
    score = _normalize_score(parsed.get("score"))
    summary = str(parsed.get("summary") or "").strip() or "No summary returned."
    issues_raw = parsed.get("issues") or []
    issues = [str(item).strip() for item in issues_raw if str(item).strip()]
    return JudgeResult(score=score, summary=summary, issues=issues, model=model)


def _create_openai_client(*, api_key: str, base_url: str | None) -> Any:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise JudgeError(
            "LLM judge requires: pip install agent-eval[judge]"
        ) from exc

    kwargs: dict[str, Any] = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def _build_user_prompt(run: Run, steps: list[Step]) -> str:
    question = str(run.input) if run.input is not None else ""
    answer = canonical_output_text(run.output)
    path = " -> ".join(step.name for step in steps)
    contexts = extract_rag_contexts(steps)
    context_block = "\n".join(f"- {ctx[:500]}" for ctx in contexts[:5]) or "(none)"
    return (
        f"User input:\n{question}\n\n"
        f"Behavior path:\n{path or '(empty)'}\n\n"
        f"Retrieved/tool context:\n{context_block}\n\n"
        f"Final answer:\n{answer}\n"
    )


def _parse_judge_json(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if not text:
        raise JudgeError("Judge model returned an empty response.")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise JudgeError("Judge model did not return valid JSON.") from None
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise JudgeError("Judge model did not return valid JSON.") from exc
    if not isinstance(parsed, dict):
        raise JudgeError("Judge model JSON must be an object.")
    return parsed


def _normalize_score(value: Any) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise JudgeError("Judge model JSON missing numeric score.") from exc
    if score < 0:
        raise JudgeError("Judge score must be non-negative.")
    if score <= 1:
        return round(score * 10, 1)
    if score <= 10:
        return round(score, 1)
    return round(min(score, 10.0), 1)
