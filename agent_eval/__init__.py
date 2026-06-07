"""AgentEval — behavioral regression testing for AI agents."""

from agent_eval._version import __version__
from agent_eval.core.trace import Trace, trace, trace_decorator
from agent_eval.instrument import instrument

__all__ = ["Trace", "trace", "trace_decorator", "instrument", "__version__"]
