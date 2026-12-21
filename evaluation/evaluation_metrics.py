from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MetricDefinition:
    """Application-level description and input requirements for one RAGAS metric.

    ``key`` is the stable internal identifier used by the service and stored
    results. ``name`` is the user-facing label. The requirement flags let the
    service mark a metric unavailable instead of calling RAGAS with missing
    evidence or inventing a score.
    """

    key: str
    name: str
    explanation: str
    requires_reference: bool = False
    requires_contexts: bool = False


METRIC_DEFINITIONS = (
    # Faithfulness needs the answer and the exact contexts used to generate it.
    MetricDefinition(
        key="faithfulness",
        name="Faithfulness",
        explanation="Checks whether the answer's claims are supported by the retrieved contexts.",
        requires_contexts=True,
    ),
    # Answer relevancy compares the question with the generated answer. It does
    # not require a reference answer or retrieved contexts.
    MetricDefinition(
        key="answer_relevancy",
        name="Answer Relevancy",
        explanation="Checks whether the answer addresses the user's question.",
    ),
    # RAGAS 0.4.4 has a reference-free precision variant that compares each
    # retrieved passage with the question and generated answer. Context recall
    # and correctness still require a trusted reference.
    MetricDefinition(
        key="context_precision",
        name="Context Precision",
        explanation="Reference-free context precision compares retrieved passages with the question and answer; it is not reference-based precision.",
        requires_contexts=True,
    ),
    MetricDefinition(
        key="context_recall",
        name="Context Recall",
        explanation="Checks how much of the reference answer is supported by the retrieved contexts.",
        requires_reference=True,
        requires_contexts=True,
    ),
    MetricDefinition(
        key="answer_correctness",
        name="Answer Correctness",
        explanation="Compares the generated answer with the supplied reference answer.",
        requires_reference=True,
    ),
)


def create_ragas_metric(
    key: str,
    *,
    llm: Any,
    embeddings: Any,
    reference_available: bool = False,
) -> Any:
    """Create the RAGAS 0.4.4 metric object used to calculate one score.

    RAGAS ``collections`` metrics expose ``ascore(**inputs)``. Some use the
    evaluator LLM only; Answer Relevancy and Answer Correctness also use
    embeddings to compare semantic meaning. Construction is deferred until an
    evaluation run, so starting the chat application does not instantiate them.
    """
    from ragas.metrics.collections import (
        AnswerCorrectness,
        AnswerRelevancy,
        ContextPrecisionWithReference,
        ContextPrecisionWithoutReference,
        ContextRecall,
        Faithfulness,
    )

    # Keep the mapping explicit so each internal key can be traced to the
    # RAGAS implementation with the same meaning.
    metric_types = {
        "faithfulness": Faithfulness,
        "answer_relevancy": AnswerRelevancy,
        "context_recall": ContextRecall,
        "answer_correctness": AnswerCorrectness,
    }
    try:
        if key == "context_precision":
            metric_type = ContextPrecisionWithReference if reference_available else ContextPrecisionWithoutReference
            return metric_type(llm=llm)
        metric_type = metric_types[key]
    except KeyError as exc:
        raise ValueError(f"Unsupported RAGAS metric: {key}") from exc

    if key in {"answer_relevancy", "answer_correctness"}:
        return metric_type(llm=llm, embeddings=embeddings)
    return metric_type(llm=llm)
