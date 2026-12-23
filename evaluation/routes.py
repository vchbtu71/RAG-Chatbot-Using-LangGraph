from __future__ import annotations

import logging
import json
from typing import Any
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, HTTPException, Path as ApiPath, Query, status
from fastapi.responses import FileResponse

from evaluation.persistence import (
    create_or_get_active_evaluation_run,
    get_answer_snapshot,
    get_answer_snapshot_by_id,
    get_evaluation_result,
    get_evaluation_run,
    list_answer_snapshots,
    list_evaluation_runs_for_answer,
    list_evaluation_runs_for_conversation,
)
from evaluation.schemas import (
    AnswerSnapshot,
    EvaluationRunRequest,
    EvaluationRunResponse,
    EvaluationRunStarted,
)


_LOGGER = logging.getLogger(__name__)
router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])
_REPORT = Path(__file__).resolve().parent / "reports" / "latest.json"


@router.get("/benchmarks/latest")
def latest_benchmark() -> dict[str, Any]:
    """Return the latest manually generated benchmark report, if present."""
    if not _REPORT.is_file():
        raise HTTPException(status_code=404, detail="No benchmark report has been generated yet.")
    try:
        payload = json.loads(_REPORT.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise HTTPException(status_code=503, detail="The latest benchmark report is unavailable.") from None
    return payload


@router.get("/benchmarks/export.csv")
def export_benchmark_csv() -> FileResponse:
    path = _REPORT.with_suffix(".csv")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="No benchmark CSV has been generated yet.")
    return FileResponse(path, media_type="text/csv; charset=utf-8", filename="rag-benchmark-latest.csv")


def _run_view(run: Any) -> EvaluationRunResponse:
    result = get_evaluation_result(run.evaluation_id)
    if result is not None:
        return EvaluationRunResponse(
            evaluation_id=result.evaluation_id,
            answer_id=result.answer_id,
            conversation_id=result.conversation_id,
            status=result.status,
            metrics=result.metrics,
            overall_score=result.overall_score,
            reference_available=result.reference_available,
            reference_answer=result.reference_answer,
            created_at=result.created_at,
            updated_at=result.updated_at,
            error=result.error,
        )
    return EvaluationRunResponse(
        evaluation_id=run.evaluation_id,
        answer_id=run.answer_id,
        conversation_id=run.conversation_id,
        status=run.status,
        metrics=[],
        overall_score=None,
        reference_available=None,
        created_at=run.created_at,
        updated_at=run.updated_at,
        error=run.error,
    )


async def _execute_evaluation(
    evaluation_id: str,
    answer_id: str,
    conversation_id: str,
    reference_answer: str | None,
) -> None:
    from evaluation.evaluation_service import evaluate_answer, record_evaluation_failure

    try:
        await evaluate_answer(
            answer_id,
            conversation_id,
            reference_answer,
            evaluation_id=evaluation_id,
        )
    except Exception as exc:
        # Do not put provider errors, request details, or credentials in API output/logs.
        _LOGGER.error(
            "Evaluation %s failed in background (%s)",
            evaluation_id,
            type(exc).__name__,
        )
        try:
            record_evaluation_failure(
                evaluation_id,
                reference_available=bool(reference_answer and reference_answer.strip()),
            )
        except Exception as persistence_exc:
            _LOGGER.error(
                "Could not persist failure for evaluation %s (%s)",
                evaluation_id,
                type(persistence_exc).__name__,
            )


@router.post(
    "/run",
    response_model=EvaluationRunStarted,
    status_code=status.HTTP_202_ACCEPTED,
)
def start_evaluation(
    request: EvaluationRunRequest,
    background_tasks: BackgroundTasks,
) -> EvaluationRunStarted:
    snapshot = get_answer_snapshot(request.answer_id, request.conversation_id)
    if snapshot is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Answer not found for the specified conversation.",
        )

    try:
        run, created = create_or_get_active_evaluation_run(request.answer_id, request.conversation_id)
    except Exception as exc:
        _LOGGER.error("Could not start evaluation (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not start evaluation.",
        ) from None

    if created:
        background_tasks.add_task(
            _execute_evaluation,
            run.evaluation_id,
            request.answer_id,
            request.conversation_id,
            request.reference_answer,
        )
    return EvaluationRunStarted(
        evaluation_id=run.evaluation_id,
        answer_id=run.answer_id,
        conversation_id=run.conversation_id,
        status=run.status,
        created_at=run.created_at,
    )


@router.get("/{evaluation_id}", response_model=EvaluationRunResponse)
def get_evaluation(
    evaluation_id: str = ApiPath(min_length=1, max_length=255),
) -> EvaluationRunResponse:
    run = get_evaluation_run(evaluation_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Evaluation not found.")
    return _run_view(run)


@router.get("/answer/{answer_id}/snapshot", response_model=AnswerSnapshot)
def get_answer_evaluation_snapshot(
    answer_id: str = ApiPath(min_length=1, max_length=255),
    conversation_id: str = Query(min_length=1, max_length=255),
) -> AnswerSnapshot:
    snapshot = get_answer_snapshot(answer_id, conversation_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail="Answer not found for the specified conversation.")
    return snapshot


@router.get("/history/{answer_id}", response_model=list[EvaluationRunResponse])
def get_answer_evaluation_history(
    answer_id: str = ApiPath(min_length=1, max_length=255),
) -> list[EvaluationRunResponse]:
    if get_answer_snapshot_by_id(answer_id) is None:
        raise HTTPException(status_code=404, detail="Answer not found.")
    return [_run_view(run) for run in list_evaluation_runs_for_answer(answer_id)]


@router.get(
    "/conversation/{conversation_id}",
    response_model=list[EvaluationRunResponse],
)
def get_conversation_evaluation_history(
    conversation_id: str = ApiPath(min_length=1, max_length=255),
) -> list[EvaluationRunResponse]:
    if not list_answer_snapshots(conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return [
        _run_view(run)
        for run in list_evaluation_runs_for_conversation(conversation_id)
    ]
