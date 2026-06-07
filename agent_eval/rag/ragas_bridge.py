from __future__ import annotations

from agent_eval.core.models import Run, Step


def compute_ragas_quality_metrics(
    *,
    question: str,
    answer: str,
    contexts: list[str],
) -> dict[str, float]:
    """
    Optional Tier-2 RAG quality metrics via Ragas.

    Requires: pip install agent-eval[rag]
    """

    try:
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, context_precision, faithfulness
    except ImportError as exc:
        raise ImportError("Ragas bridge requires: pip install agent-eval[rag]") from exc

    try:
        from datasets import Dataset
    except ImportError as exc:
        raise ImportError("Ragas bridge requires: pip install datasets") from exc

    dataset = Dataset.from_dict(
        {
            "question": [question],
            "answer": [answer],
            "contexts": [contexts],
            "ground_truth": [answer],
        }
    )
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
    )
    row = result.to_pandas().iloc[0]
    return {
        "faithfulness": float(row.get("faithfulness", 0.0)),
        "answer_relevancy": float(row.get("answer_relevancy", 0.0)),
        "context_precision": float(row.get("context_precision", 0.0)),
    }


def extract_rag_contexts(steps: list[Step]) -> list[str]:
    contexts: list[str] = []
    for step in steps:
        if step.type.value == "retrieval" and step.output:
            if isinstance(step.output, list):
                for item in step.output:
                    if isinstance(item, dict) and "text" in item:
                        contexts.append(str(item["text"]))
                    else:
                        contexts.append(str(item))
            else:
                contexts.append(str(step.output))
    return contexts


def attach_quality_metrics_to_run(run: Run, steps: list[Step]) -> dict[str, float]:
    from agent_eval.core.models import canonical_output_text

    question = str(run.input) if run.input is not None else ""
    answer = canonical_output_text(run.output)
    contexts = extract_rag_contexts(steps)
    if not contexts:
        contexts = [""]
    return compute_ragas_quality_metrics(question=question, answer=answer, contexts=contexts)
