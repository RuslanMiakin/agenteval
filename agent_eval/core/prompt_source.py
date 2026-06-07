from __future__ import annotations

import ast
from pathlib import Path

from agent_eval.core.models import PromptSource


def prompt_source_for_variable(module_path: Path, variable: str, value: str) -> PromptSource:
    """Locate the assignment line of a module-level string variable."""
    try:
        source = module_path.read_text(encoding="utf-8")
        tree = ast.parse(source)
    except (OSError, SyntaxError):
        return PromptSource(
            file=str(module_path),
            line=0,
            variable=variable,
            preview=_preview(value),
        )

    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == variable:
                    return PromptSource(
                        file=str(module_path.resolve()),
                        line=node.lineno,
                        variable=variable,
                        preview=_preview(value),
                    )
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == variable:
                return PromptSource(
                    file=str(module_path.resolve()),
                    line=node.lineno,
                    variable=variable,
                    preview=_preview(value),
                )

    return PromptSource(
        file=str(module_path.resolve()),
        line=0,
        variable=variable,
        preview=_preview(value),
    )


def _preview(text: str, limit: int = 80) -> str:
    one_line = " ".join(text.split())
    if len(one_line) <= limit:
        return one_line
    return one_line[: limit - 3] + "..."
