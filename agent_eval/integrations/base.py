from __future__ import annotations

from typing import Any, Protocol


class RuntimeAdapter(Protocol):
    def instrument(self, agent: Any, *, agent_name: str, **kwargs: Any) -> Any: ...
