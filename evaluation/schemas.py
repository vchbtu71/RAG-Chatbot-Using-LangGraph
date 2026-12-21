from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


EvaluationStatus = Literal["pending", "running", "completed", "failed"]
MetricStatus = Literal["completed", "unavailable", "failed"]


class RetrievedContext(BaseModel):
    """A context item exactly as returned to the graph's chat node."""

    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class AnswerSnapshot(BaseModel):
    answer_id: str
    conversation_id: str
    question: str
    answer: str
    contexts: list[RetrievedContext] = Field(default_factory=list)
    grounding_valid: bool | None = None
    grounding_status: str | None = None
    selected_route: str | None = None
    selected_document_ids: list[str] = Field(default_factory=list)
    retrieval_status: str | None = None
    retrieval_counts: dict[str, int] = Field(default_factory=dict)
    retrieved_chunk_count: int = 0
    captured_at: datetime


class EvaluationRun(BaseModel):
    evaluation_id: str
    answer_id: str
    conversation_id: str
    status: EvaluationStatus
    created_at: datetime
    updated_at: datetime
    error: str | None = None


class MetricResult(BaseModel):
    metric_name: str
    score: float | None = None
    status: MetricStatus
    explanation: str
    evaluated_at: datetime


class EvaluationResult(BaseModel):
    evaluation_id: str
    answer_id: str
    conversation_id: str
    status: EvaluationStatus
    reference_available: bool
    reference_answer: str | None = None
    overall_score: float | None = None
    metrics: list[MetricResult]
    created_at: datetime
    updated_at: datetime
    error: str | None = None


class EvaluationRunRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    answer_id: str = Field(min_length=1, max_length=255)
    conversation_id: str = Field(min_length=1, max_length=255)
    reference_answer: str | None = Field(default=None, max_length=50000)


class EvaluationRunStarted(BaseModel):
    evaluation_id: str
    answer_id: str
    conversation_id: str
    status: EvaluationStatus
    created_at: datetime


class EvaluationRunResponse(BaseModel):
    evaluation_id: str
    answer_id: str
    conversation_id: str
    status: EvaluationStatus
    metrics: list[MetricResult] = Field(default_factory=list)
    overall_score: float | None = None
    reference_available: bool | None = None
    reference_answer: str | None = None
    created_at: datetime
    updated_at: datetime
    error: str | None = None
