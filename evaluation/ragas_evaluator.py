from __future__ import annotations

import asyncio
import math
import os
from dataclasses import dataclass, field
from typing import Any

from ragas.embeddings.base import BaseRagasEmbedding


class EvaluatorConfigurationError(ValueError):
    """Raised when evaluator settings are missing or invalid."""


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
) -> tuple[float, str | None]:
    from evaluation.evaluation_metrics import create_ragas_metric

    metric = create_ragas_metric(key, llm=models.llm, embeddings=models.embeddings)
    result = await metric.ascore(**inputs)
    score = float(result.value)
    if not math.isfinite(score):
        raise ValueError(f"RAGAS returned a non-finite score for {key}.")
    reason = getattr(result, "reason", None)
    return score, str(reason) if reason else None
