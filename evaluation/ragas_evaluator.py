from __future__ import annotations

import asyncio
import math
import os
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from dataclasses import dataclass, field
from typing import Any

from ragas.embeddings.base import BaseRagasEmbedding


class EvaluatorConfigurationError(ValueError):
    """Raised when evaluator settings are missing or invalid."""


_METRIC_CALLS = asyncio.Semaphore(2)


def _underlying_exception(exc: Exception) -> Exception:
    """Unwrap provider errors kept inside Instructor's retry diagnostics."""
    grouped = getattr(exc, "exceptions", None)
    if grouped:
        for nested in grouped:
            if isinstance(nested, Exception):
                return _underlying_exception(nested)
    attempts = getattr(exc, "failed_attempts", None) or ()
    if attempts:
        nested = getattr(attempts[-1], "exception", None)
        if isinstance(nested, Exception) and nested is not exc:
            return _underlying_exception(nested)
    for nested in (getattr(exc, "__cause__", None), getattr(exc, "__context__", None)):
        if isinstance(nested, Exception) and nested is not exc:
            return _underlying_exception(nested)
    return exc


def describe_evaluation_error(exc: Exception) -> str:
    """Return an actionable but sanitized explanation; never include raw prompts or provider bodies."""
    root = _underlying_exception(exc)
    name = type(root).__name__
    response = getattr(root, "response", None)
    status_code = getattr(root, "status_code", None) or getattr(response, "status_code", None)
    if name in {"RateLimitError", "RateLimitExceeded"} or status_code == 429:
        return "Evaluation temporarily rate limited. Retry later."
    if status_code in {401, 403} or name in {"AuthenticationError", "PermissionDeniedError"}:
        return "Evaluator authentication or model access failed. Check the evaluator configuration."
    if status_code == 404 or name == "NotFoundError":
        return "The configured evaluator model was not found or is unavailable to this account."
    if name in {"APIConnectionError", "APITimeoutError", "ConnectError", "ConnectTimeout", "ReadTimeout", "TimeoutException", "PermissionError"}:
        return "Evaluation provider is unreachable or timed out. Retry when connectivity is restored."
    if isinstance(status_code, int) and (status_code == 408 or status_code == 409 or status_code >= 500):
        return "The evaluation provider returned a temporary service error. Retry later."
    if type(exc).__name__ == "InstructorRetryException" or name in {"ValidationError", "ResponseValidationError"}:
        return "Evaluator returned an invalid structured response after its schema retries."
    if isinstance(exc, EvaluatorConfigurationError):
        return "Evaluator configuration is incomplete or invalid. Check the configured model and embedding settings."
    if "embed" in name.lower() or "fastembed" in name.lower():
        return "The local evaluator embedding model could not initialize. Check its model and cache configuration."
    return "Evaluation failed because the evaluator could not complete this metric. Check evaluator configuration and retry."


def evaluation_error_diagnostics(exc: Exception) -> tuple[str, int | None]:
    """Allow-list-safe diagnostic fields for application logs."""
    root = _underlying_exception(exc)
    response = getattr(root, "response", None)
    status_code = getattr(root, "status_code", None) or getattr(response, "status_code", None)
    return type(root).__name__, status_code if isinstance(status_code, int) else None


def _retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or {}
    value = headers.get("retry-after") if hasattr(headers, "get") else None
    if value is None:
        value = getattr(exc, "retry_after", None)
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(str(value))
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


def _is_transient_provider_error(exc: Exception) -> bool:
    root = _underlying_exception(exc)
    name = type(root).__name__
    status_code = getattr(root, "status_code", None)
    response = getattr(root, "response", None)
    status_code = status_code or getattr(response, "status_code", None)
    return (
        name in {"APIConnectionError", "APITimeoutError", "ConnectError", "ConnectTimeout", "ReadTimeout", "TimeoutException", "RateLimitError"}
        or status_code in {408, 409, 429}
        or (isinstance(status_code, int) and status_code >= 500)
    )


@dataclass(frozen=True)
class EvaluatorConfig:
    groq_api_key: str = field(repr=False)
    llm_model: str = "openai/gpt-oss-120b"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    temperature: float = 0.0
    groq_base_url: str = "https://api.groq.com/openai/v1"

    def __post_init__(self) -> None:
        if not self.groq_api_key.strip():
            raise EvaluatorConfigurationError("A Groq API key is required for RAGAS evaluation.")
        if not self.llm_model.strip():
            raise EvaluatorConfigurationError("RAGAS_GROQ_MODEL cannot be empty.")
        if not self.embedding_model.strip():
            raise EvaluatorConfigurationError("RAGAS_EMBEDDING_MODEL cannot be empty.")
        if not self.groq_base_url.startswith(("https://", "http://")):
            raise EvaluatorConfigurationError("RAGAS_GROQ_BASE_URL must be an HTTP(S) URL.")
        if not 0 <= self.temperature <= 2:
            raise EvaluatorConfigurationError(
                "RAGAS_GROQ_TEMPERATURE must be between 0 and 2."
            )

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> "EvaluatorConfig":
        if environ is None:
            from dotenv import load_dotenv

            load_dotenv()
            values = os.environ
        else:
            values = environ
        api_key = (values.get("RAGAS_GROQ_API_KEY") or values.get("GROQ_API_KEY") or "").strip()
        if not api_key:
            raise EvaluatorConfigurationError(
                "Set RAGAS_GROQ_API_KEY or GROQ_API_KEY to enable RAGAS evaluation."
            )

        model = values.get("RAGAS_GROQ_MODEL", "openai/gpt-oss-120b").strip()
        embedding_model = values.get(
            "RAGAS_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ).strip()
        if not model:
            raise EvaluatorConfigurationError("RAGAS_GROQ_MODEL cannot be empty.")
        if not embedding_model:
            raise EvaluatorConfigurationError("RAGAS_EMBEDDING_MODEL cannot be empty.")
        base_url = values.get("RAGAS_GROQ_BASE_URL", "https://api.groq.com/openai/v1").strip()
        if not base_url.startswith(("https://", "http://")):
            raise EvaluatorConfigurationError("RAGAS_GROQ_BASE_URL must be an HTTP(S) URL.")
        try:
            temperature = float(values.get("RAGAS_GROQ_TEMPERATURE", "0"))
        except ValueError as exc:
            raise EvaluatorConfigurationError(
                "RAGAS_GROQ_TEMPERATURE must be a number between 0 and 2."
            ) from exc
        if not 0 <= temperature <= 2:
            raise EvaluatorConfigurationError(
                "RAGAS_GROQ_TEMPERATURE must be between 0 and 2."
            )
        return cls(
            groq_api_key=api_key,
            llm_model=model,
            embedding_model=embedding_model,
            temperature=temperature,
            groq_base_url=base_url.rstrip("/"),
        )


class MatchingFastEmbedEmbeddings(BaseRagasEmbedding):
    """Local embeddings using the same model configured for Qdrant retrieval."""

    def __init__(self, model_name: str) -> None:
        super().__init__()
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise EvaluatorConfigurationError(
                "FastEmbed is required for RAGAS embeddings; install the project dependencies."
            ) from exc
        self._model = TextEmbedding(model_name=model_name, cache_dir=os.getenv("FASTEMBED_CACHE_PATH"))

    @staticmethod
    def _as_list(vector: Any) -> list[float]:
        return vector.tolist() if hasattr(vector, "tolist") else list(vector)

    def embed_text(self, text: str, **kwargs: Any) -> list[float]:
        return self._as_list(next(iter(self._model.embed([text]))))

    async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
        return await asyncio.to_thread(self.embed_text, text)


@dataclass
class EvaluatorModels:
    llm: Any
    embeddings: Any
    client: Any = None


async def build_evaluator_models(config: EvaluatorConfig) -> EvaluatorModels:
    """Create isolated evaluation models, leaving chatbot generation unchanged."""
    try:
        import instructor
        from openai import AsyncOpenAI
        from ragas.llms import llm_factory
    except ImportError as exc:
        raise EvaluatorConfigurationError(
            "RAGAS could not load its evaluator dependencies. Verify the locked project dependencies."
        ) from exc

    embeddings = await asyncio.to_thread(
        MatchingFastEmbedEmbeddings,
        config.embedding_model,
    )
    groq_client = AsyncOpenAI(
        api_key=config.groq_api_key,
        base_url=config.groq_base_url,
        timeout=max(5.0, min(90.0, float(os.getenv("RAGAS_REQUEST_TIMEOUT_SECONDS", "30")))),
        # Retry policy is explicit in score_metric so attempts and delays are bounded.
        max_retries=0,
    )
    try:
        llm = llm_factory(
            config.llm_model,
            provider="groq",
            client=groq_client,
            # RAGAS faithfulness uses nested structured outputs. Groq's default
            # best-effort JSON mode can reject these generations with HTTP 400;
            # strict JSON Schema is supported by the configured GPT-OSS model.
            mode=instructor.Mode.JSON_SCHEMA,
            # Faithfulness emits one verdict and rationale per answer claim.
            # The RAGAS default of 1024 tokens truncates long answers' JSON.
            max_tokens=4096,
            temperature=config.temperature,
        )
    except Exception:
        await groq_client.close()
        raise
    return EvaluatorModels(llm=llm, embeddings=embeddings, client=groq_client)


async def score_metric(
    key: str,
    inputs: dict[str, Any],
    *,
    models: EvaluatorModels,
    reference_available: bool = False,
) -> tuple[float, str | None]:
    from evaluation.evaluation_metrics import create_ragas_metric

    metric = create_ragas_metric(
        key,
        llm=models.llm,
        embeddings=models.embeddings,
        reference_available=reference_available,
    )
    max_retries = max(0, min(2, int(os.getenv("RAGAS_TRANSIENT_RETRIES", "2"))))
    async with _METRIC_CALLS:
        for attempt in range(max_retries + 1):
            try:
                result = await metric.ascore(**inputs)
                break
            except Exception as exc:
                if not _is_transient_provider_error(exc) or attempt >= max_retries:
                    raise
                retry_after = _retry_after_seconds(_underlying_exception(exc))
                delay = min(8.0, retry_after if retry_after is not None else 0.4 * (2**attempt))
                await asyncio.sleep(delay)
    score = float(result.value)
    if not math.isfinite(score):
        raise ValueError(f"RAGAS returned a non-finite score for {key}.")
    reason = getattr(result, "reason", None)
    return score, str(reason) if reason else None
