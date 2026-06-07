from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from agent_eval.check.verdict import run_check
from agent_eval.core.trace import Trace


@dataclass
class TestCase:
    name: str
    input: Any
    evaluators: list[str | dict[str, Any]]


@dataclass
class TestSuite:
    agent: str
    agent_name: str
    cases: list[TestCase]


def load_suite(path: Path) -> TestSuite:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    agent_path = data["agent"]
    module_path, _, fn_name = agent_path.partition(":")
    if not fn_name:
        raise ValueError("agent must be module.path:function_name")

    cases = []
    for item in data.get("cases") or []:
        cases.append(
            TestCase(
                name=item["name"],
                input=item.get("input"),
                evaluators=item.get("evaluators") or [],
            )
        )
    agent_name = data.get("agent_name") or fn_name.replace("_", "-")
    return TestSuite(agent=agent_path, agent_name=agent_name, cases=cases)


def import_callable(spec: str):
    module_path, _, fn_name = spec.partition(":")
    module = importlib.import_module(module_path)
    return getattr(module, fn_name)


def run_suite(path: Path, *, baseline: Path | None = None) -> int:
    suite = load_suite(path)
    fn = import_callable(suite.agent)

    for case in suite.cases:
        with Trace(agent_name=suite.agent_name, auto_check=False) as tr:
            tr.set_input(case.input)
            tr.tags["dataset_case"] = case.name
            if case.input is not None and not isinstance(case.input, dict):
                result = fn(case.input)
            elif isinstance(case.input, dict):
                result = fn(**case.input)
            else:
                result = fn()
            tr._output = result
            for spec in case.evaluators:
                from agent_eval.core.evaluator import parse_evaluator_spec

                name, kwargs = parse_evaluator_spec(spec)
                tr.evaluate(name, **kwargs)

    check = run_check(agent_name=suite.agent_name, baseline_path=baseline, emit=True)
    return check.exit_code


def run_suites(paths: list[Path], *, baseline: Path | None = None) -> int:
    exit_code = 0
    for path in paths:
        code = run_suite(path, baseline=baseline)
        if code != 0:
            exit_code = code
    return exit_code
