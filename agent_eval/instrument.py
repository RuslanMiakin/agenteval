from __future__ import annotations

from typing import Any

_FRAMEWORKS = {
    "pydanticai",
    "pydantic_ai",
    "langgraph",
    "openai",
    "openai_sdk",
    "crewai",
    "openclaw",
    "langchain",
}


def instrument(
    agent: Any,
    *,
    agent_name: str,
    framework: str | None = None,
    auto_check: bool = True,
    **kwargs: Any,
) -> Any:
    """
    One-line runtime hook for supported agent frameworks.

    Examples:
        agent = agent_eval.instrument(bot, agent_name="order-bot", framework="pydanticai")
        graph = agent_eval.instrument(app, agent_name="research", framework="langgraph")
    """
    resolved = framework or _detect_framework(agent)
    if resolved in {"pydanticai", "pydantic_ai"}:
        from agent_eval.integrations.pydanticai import instrument_pydanticai

        return instrument_pydanticai(agent, agent_name=agent_name, auto_check=auto_check)
    if resolved == "langgraph":
        from agent_eval.integrations.langgraph import instrument_langgraph

        return instrument_langgraph(agent, agent_name=agent_name, auto_check=auto_check)
    if resolved in {"openai", "openai_sdk"}:
        from agent_eval.integrations.openai_sdk import instrument_openai

        return instrument_openai(agent, agent_name=agent_name, auto_check=auto_check)
    if resolved == "crewai":
        from agent_eval.integrations.crewai import trace_crew

        return trace_crew(agent, agent_name=agent_name, auto_check=auto_check)
    if resolved == "openclaw":
        from agent_eval.integrations.openclaw import instrument_openclaw

        return instrument_openclaw(agent, agent_name=agent_name, auto_check=auto_check)
    if resolved == "langchain":
        from agent_eval.integrations.langchain import instrument_langchain_runnable

        return instrument_langchain_runnable(agent, agent_name=agent_name, auto_check=auto_check)
    raise ValueError(
        f"Unknown framework {resolved!r}. Supported: {sorted(_FRAMEWORKS)}. "
        "Use @agent_eval.trace for custom agents."
    )


def _detect_framework(agent: Any) -> str:
    type_name = type(agent).__name__.lower()
    module = type(agent).__module__.lower()

    if "pydantic_ai" in module or type_name == "agent":
        if "pydantic_ai" in module:
            return "pydanticai"
    if "langgraph" in module or hasattr(agent, "invoke"):
        return "langgraph"
    if "openai" in module and hasattr(getattr(agent, "chat", None), "completions"):
        return "openai"
    if "crewai" in module and hasattr(agent, "kickoff"):
        return "crewai"
    if "openclaw" in module:
        return "openclaw"
    if "langchain" in module and hasattr(agent, "invoke"):
        return "langchain"

    raise ValueError(
        "Could not detect agent framework. Pass framework= explicitly "
        "(pydanticai, langgraph, openai, crewai, openclaw, langchain)."
    )
