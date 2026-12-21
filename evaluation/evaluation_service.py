from __future__ import annotations

from datetime import datetime, timezone
import logging
from statistics import mean
from typing import Any, Awaitable, Callable

from evaluation.evaluation_metrics import METRIC_DEFINITIONS, MetricDefinition
from evaluation.persistence import (
    create_evaluation_run,
    get_evaluation_result,
    get_evaluation_run,
    get_answer_snapshot,
    save_evaluation_result,
    update_evaluation_run,
)
from evaluation.ragas_evaluator import (
    EvaluatorConfig,
    EvaluatorModels,
    build_evaluator_models,
    score_metric,
)
from evaluation.schemas import EvaluationResult, MetricResult


MetricRunner = Callable[
    [str, dict[str, Any]], Awaitable[tuple[float, str | None]]
]

_LOGGER = logging.getLogger(__name__)


class AnswerSnapshotNotFound(LookupError):
    """The requested answer ID does not belong to this conversation."""


def _unavailable_result(
    definition: MetricDefinition,
    explanation: str,
) -> MetricResult:
    return MetricResult(
        metric_name=definition.name,
        score=None,
        status="unavailable",
        explanation=explanation,
        evaluated_at=datetime.now(timezone.utc),
    )


def _metric_inputs(
    key: str,
    *,
    question: str,
    answer: str,
    contexts: list[str],
    reference_answer: str | None,
) -> dict[str, Any]:
    """Translate the stored answer snapshot into the selected metric's schema.

    The keys here match the RAGAS 0.4.4 collections API. In particular,
    ``retrieved_contexts`` always comes from the original snapshot; this helper
    never calls the retriever. ``reference`` is only the trusted value supplied
    for this run and is never populated from ``answer``.
    """
    if key == "answer_relevancy":
        return {"user_input": question, "response": answer}
    if key == "faithfulness":
        return {
            "user_input": question,
            "response": answer,
            "retrieved_contexts": contexts,
        }
    if key == "context_precision":
        if reference_answer:
            return {
                "user_input": question,
                "reference": reference_answer,
                "retrieved_contexts": contexts,
            }
        return {"user_input": question, "response": answer, "retrieved_contexts": contexts}
    if key == "context_recall":
        if not reference_answer:
            raise ValueError(f"{key} requires a reference answer.")
        return {
            "user_input": question,
            "reference": reference_answer,
            "retrieved_contexts": contexts,
        }
    if key == "answer_correctness":
        if not reference_answer:
            raise ValueError("answer_correctness requires a reference answer.")
        return {
            "user_input": question,
            "response": answer,
            "reference": reference_answer,
        }
    raise ValueError(f"Unsupported RAGAS metric: {key}")


from observability import private_evaluation


@private_evaluation
async def evaluate_answer(
    answer_id: str,
    conversation_id: str,
    reference_answer: str | None = None,
    *,
    evaluator_config: EvaluatorConfig | None = None,
    metric_runner: MetricRunner | None = None,
    models: EvaluatorModels | None = None,
    evaluation_id: str | None = None,
) -> EvaluationResult:
    """Evaluate a stored Phase 2 snapshot without repeating retrieval or generation."""
    snapshot = get_answer_snapshot(answer_id, conversation_id)
    if snapshot is None:
        raise AnswerSnapshotNotFound(
            f"No captured answer {answer_id!r} exists in conversation {conversation_id!r}."
        )

    reference_answer = reference_answer.strip() if reference_answer and reference_answer.strip() else None
    if evaluation_id is None:
        run = create_evaluation_run(answer_id, conversation_id)
    else:
        run = get_evaluation_run(evaluation_id)
        if (
            run is None
            or run.answer_id != answer_id
            or run.conversation_id != conversation_id
        ):
            raise AnswerSnapshotNotFound("The evaluation run does not match the requested answer.")
    update_evaluation_run(run.evaluation_id, "running")

    contexts = [context.content for context in snapshot.contexts]
    results: list[MetricResult] = []
    runnable: list[tuple[MetricDefinition, dict[str, Any]]] = []
    for definition in METRIC_DEFINITIONS:
        if definition.requires_reference and reference_answer is None:
            results.append(_unavailable_result(
                definition,
                "A reference answer is required for this metric; none was supplied.",
            ))
        elif definition.requires_contexts and not contexts:
            results.append(_unavailable_result(
                definition,
                "No retrieved contexts were captured for this answer.",
            ))
        else:
            runnable.append((definition, _metric_inputs(
                definition.key,
                question=snapshot.question,
                answer=snapshot.answer,
                contexts=contexts,
                reference_answer=reference_answer,
            )))

    model_error: Exception | None = None
    owns_models = False
    if runnable and metric_runner is None and models is None:
        try:
            config = evaluator_config or EvaluatorConfig.from_env()
            models = await build_evaluator_models(config)
            owns_models = True
        except Exception as exc:
            model_error = exc

    try:
        for definition, inputs in runnable:
            evaluated_at = datetime.now(timezone.utc)
            try:
                if metric_runner is not None:
                    score, reason = await metric_runner(definition.key, inputs)
                elif model_error is not None:
                    raise model_error
                else:
                    assert models is not None
                    score, reason = await score_metric(
                        definition.key,
                        inputs,
                        models=models,
                        reference_available=reference_answer is not None,
                    )
                explanation = definition.explanation
                if reason:
                    explanation = f"{explanation} RAGAS note: {reason}"
                results.append(MetricResult(
                    metric_name=definition.name,
                    score=float(score),
                    status="completed",
                    explanation=explanation,
                    evaluated_at=evaluated_at,
                ))
            except Exception as exc:
                from evaluation.ragas_evaluator import describe_evaluation_error, evaluation_error_diagnostics

                explanation = describe_evaluation_error(exc)
                root_type, status_code = evaluation_error_diagnostics(exc)
                _LOGGER.warning(
                    "RAGAS metric failed metric=%s error_type=%s provider_status=%s",
                    definition.key,
                    root_type,
                    status_code,
                )
                results.append(MetricResult(
                    metric_name=definition.name,
                    score=None,
                    status="failed",
                    explanation=explanation,
                    evaluated_at=evaluated_at,
                ))
    finally:
        if owns_models and models and models.client is not None:
            await models.client.close()

    final_status = "failed" if any(result.status == "failed" for result in results) else "completed"
    completed_scores = [result.score for result in results if result.status == "completed" and result.score is not None]
    finished_at = datetime.now(timezone.utc)
    evaluation_result = EvaluationResult(
        evaluation_id=run.evaluation_id,
        answer_id=answer_id,
        conversation_id=conversation_id,
        status=final_status,
        reference_available=reference_answer is not None,
        reference_answer=reference_answer,
        overall_score=(
            mean(completed_scores)
            if len(completed_scores) == len(METRIC_DEFINITIONS)
            else None
        ),
        metrics=sorted(results, key=lambda item: next(
            index for index, definition in enumerate(METRIC_DEFINITIONS)
            if definition.name == item.metric_name
        )),
        created_at=run.created_at,
        updated_at=finished_at,
        error=(
            "One or more metrics failed. See metric explanations for details."
            if final_status == "failed"
            else None
        ),
    )

    save_evaluation_result(evaluation_result)
    from evaluation.persistence import generation_trace
    from observability import export, opaque
    trace_id = generation_trace(answer_id, conversation_id)
    if trace_id:
        for metric in evaluation_result.metrics:
            if metric.status == "completed" and metric.score is not None:
                export("create_feedback", run_id=trace_id, key=metric.metric_name, score=metric.score,
                       source_info={"evaluation_ref": opaque(evaluation_result.evaluation_id)})

    return evaluation_result


def record_evaluation_failure(
    evaluation_id: str,
    *,
    reference_available: bool = False,
) -> EvaluationResult | None:
    """Persist a sanitized failure result for an unexpected background exception."""
    run = get_evaluation_run(evaluation_id)
    if run is None:
        return None
    existing = get_evaluation_result(evaluation_id)
    if existing is not None:
        return existing

    finished_at = datetime.now(timezone.utc)
    result = EvaluationResult(
        evaluation_id=run.evaluation_id,
        answer_id=run.answer_id,
        conversation_id=run.conversation_id,
        status="failed",
        reference_available=reference_available,
        overall_score=None,
        metrics=[
            MetricResult(
                metric_name=definition.name,
                score=None,
                status="failed",
                explanation="Evaluation failed before this metric completed.",
                evaluated_at=finished_at,
            )
            for definition in METRIC_DEFINITIONS
        ],
        created_at=run.created_at,
        updated_at=finished_at,
        error="Evaluation failed during background processing.",
    )
    save_evaluation_result(result)
    return result
