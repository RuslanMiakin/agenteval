"""RAG docs bot — offline demo for AgentEval RAG mode."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agent_eval.core.prompt_source import prompt_source_for_variable
from agent_eval.core.trace import Trace

CHUNK_SIZE = 512
SYSTEM_PROMPT = "Answer only from retrieved policy documents."


def run_docs_bot(query: str) -> str:
    module_path = Path(__file__)
    source = prompt_source_for_variable(module_path, "SYSTEM_PROMPT", SYSTEM_PROMPT)

    with Trace(agent_name="docs-bot", auto_check=False) as tr:
        tr.set_prompt(SYSTEM_PROMPT, source=source)
        tr.set_model("mock")
        tr.set_rag_config(
            chunk_size=CHUNK_SIZE,
            embedder="mock-embed-v1",
            top_k=5,
            reranker="mock-rerank",
        )
        tr.set_input(query)

        chunks = [
            {"source": "policy.pdf", "text": "Refunds within 30 days."},
            {"source": "faq.pdf", "text": "Contact support for order status."},
        ]
        if CHUNK_SIZE >= 2048:
            chunks = chunks[:1]

        tr.step(
            "retrieve",
            type="retrieval",
            input=query,
            output=chunks,
            metadata={
                "chunk_count": len(chunks),
                "source_ids": [c["source"] for c in chunks],
                "context_tokens": sum(len(c["text"]) for c in chunks) // 4,
                "top_k": 5,
                "reranker": "mock-rerank",
            },
        )
        tr.step("rerank", type="llm", input=query, output=chunks)
        answer = "Refunds are available within 30 days [policy.pdf]."
        tr.step("answer", type="llm", input=query, output=answer)
        tr.score("quality", 0.91)
        tr._output = answer
        return answer


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "What is the refund policy?"
    print(run_docs_bot(q))
