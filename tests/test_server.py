from __future__ import annotations

import pytest

from agent_eval.core.models import StepType
from agent_eval.core.trace import Trace
from agent_eval.storage.memory import InMemoryBackend


@pytest.fixture
def storage_with_run() -> InMemoryBackend:
    storage = InMemoryBackend()
    with Trace(agent_name="order-bot", storage=storage, auto_check=False) as tr:
        tr.set_input("Where is order #12345?")
        tr.step("retrieve", type=StepType.RETRIEVAL, output=["kb"])
        tr.step("search_orders", type=StepType.TOOL_CALL, output={"status": "ok"})
        tr.step("answer", type=StepType.LLM, output="Shipped.")
        tr._output = "Shipped."
    return storage


def test_server_requires_fastapi(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "fastapi":
            raise ImportError("no fastapi")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    import importlib

    import agent_eval.server.app as server_mod

    importlib.reload(server_mod)
    with pytest.raises(ImportError, match="agent-eval\\[server\\]"):
        server_mod.create_app()


@pytest.mark.skipif(
    not __import__("importlib").util.find_spec("fastapi"),
    reason="fastapi not installed",
)
def test_server_endpoints(storage_with_run: InMemoryBackend) -> None:
    from fastapi.testclient import TestClient

    from agent_eval.server.app import create_app

    client = TestClient(create_app(storage=storage_with_run))
    assert client.get("/health").json() == {"status": "ok"}

    runs = client.get("/runs").json()
    assert len(runs) == 1
    run_id = runs[0]["id"]

    detail = client.get(f"/runs/{run_id}").json()
    assert len(detail["steps"]) == 3
    assert detail["run"]["agent_name"] == "order-bot"

    missing = client.get("/runs/does-not-exist")
    assert missing.status_code == 404

    compare = client.get(f"/runs/{run_id}/compare")
    assert compare.status_code in {200, 404}
