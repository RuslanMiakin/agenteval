from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from agent_eval.core.models import Run

EvaluatorFn = Callable[..., dict[str, Any]]

_REGISTRY: dict[str, EvaluatorFn] = {}


def register_evaluator(name: str) -> Callable[[EvaluatorFn], EvaluatorFn]:
    def decorator(fn: EvaluatorFn) -> EvaluatorFn:
        _REGISTRY[name] = fn
        return fn

    return decorator


def run_evaluator(name: str, run: Run, **kwargs: Any) -> dict[str, Any]:
    if name not in _REGISTRY:
        raise ValueError(f"Unknown evaluator: {name}. Built-in: {list(_REGISTRY)}")
    return _REGISTRY[name](run, **kwargs)


@register_evaluator("exact_match")
def exact_match(run: Run, *, expected: str, **_: Any) -> dict[str, Any]:
    from agent_eval.core.models import canonical_output_text

    actual = canonical_output_text(run.output)
    ok = actual == expected
    return {"pass": ok, "score": 1.0 if ok else 0.0}


@register_evaluator("contains")
def contains(run: Run, *, expected: str, **_: Any) -> dict[str, Any]:
    from agent_eval.core.models import canonical_output_text

    actual = canonical_output_text(run.output)
    ok = expected in actual
    return {"pass": ok, "score": 1.0 if ok else 0.0}


@register_evaluator("json_schema")
def json_schema(run: Run, *, schema: dict[str, Any], **_: Any) -> dict[str, Any]:
    try:
        import jsonschema
    except ImportError as exc:
        raise ImportError("json_schema evaluator requires: pip install jsonschema") from exc

    output = run.output
    if isinstance(output, str):
        output = json.loads(output)
    jsonschema.validate(instance=output, schema=schema)
    return {"pass": True, "score": 1.0}


def parse_evaluator_spec(spec: str | dict[str, Any]) -> tuple[str, dict[str, Any]]:
    if isinstance(spec, str):
        return spec, {}
    if len(spec) != 1:
        raise ValueError(f"Invalid evaluator spec: {spec}")
    name, kwargs = next(iter(spec.items()))
    if kwargs is None:
        kwargs = {}
    if not isinstance(kwargs, dict):
        kwargs = {"expected": kwargs}
    return str(name), kwargs
