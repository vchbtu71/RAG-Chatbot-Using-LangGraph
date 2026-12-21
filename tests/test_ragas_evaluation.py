from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from evaluation.evaluation_service import evaluate_answer
from evaluation.persistence import (
    get_evaluation_result,
    get_answer_snapshot,
    list_evaluation_runs,
    save_answer_snapshot,
)
from evaluation.ragas_evaluator import (
    EvaluatorConfigurationError,
    EvaluatorConfig,
    build_evaluator_models,
    score_metric,
)
from evaluation.schemas import RetrievedContext


class FakeMetric:
    def __init__(self, value: float = 0.75, reason: str | None = "mocked RAGAS explanation"):
        self.value = value
        self.reason = reason
        self.inputs = None

    async def ascore(self, **inputs):
        self.inputs = inputs
        return SimpleNamespace(value=self.value, reason=self.reason)


class RagasEvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.previous_db_path = os.environ.get("EVALUATION_DB_PATH")
        os.environ["EVALUATION_DB_PATH"] = str(Path(self.tempdir.name) / "evaluation.db")
        self.answer_id = "answer-eval-1"
        self.conversation_id = "conversation-eval-1"

    def tearDown(self) -> None:
        if self.previous_db_path is None:
            os.environ.pop("EVALUATION_DB_PATH", None)
        else:
            os.environ["EVALUATION_DB_PATH"] = self.previous_db_path
        self.tempdir.cleanup()

    def save_snapshot(self, contexts: list[str] | None = None) -> None:
        save_answer_snapshot(
            answer_id=self.answer_id,
            conversation_id=self.conversation_id,
            question="Where is the Eiffel Tower?",
            answer="It is in Paris.",
            contexts=[
                RetrievedContext(content=context, metadata={"page": 2})
                for context in (
                    contexts
                    if contexts is not None
                    else ["Source: guide.pdf\nThe tower is in Paris."]
                )
            ],
        )

    @staticmethod
    def fake_runner(calls: list[tuple[str, dict]], *, fail: set[str] | None = None):
        failures = fail or set()

        async def run(key: str, inputs: dict):
            calls.append((key, inputs))
            if key in failures:
                raise RuntimeError(f"mock failure in {key}")
            return 0.8, "mocked judge reason"

        return run

    def test_faithfulness_metric_uses_exact_stored_context_text(self) -> None:
        self.save_snapshot()
        calls: list[tuple[str, dict]] = []
        result = asyncio.run(evaluate_answer(
            self.answer_id,
            self.conversation_id,
            metric_runner=self.fake_runner(calls),
        ))

        faithfulness = next(metric for metric in result.metrics if metric.metric_name == "Faithfulness")
        self.assertEqual(faithfulness.score, 0.8)
        self.assertEqual(calls[0][0], "faithfulness")
        self.assertEqual(calls[0][1]["retrieved_contexts"], ["Source: guide.pdf\nThe tower is in Paris."])

    def test_answer_relevancy_runs_without_reference(self) -> None:
        self.save_snapshot()
        calls: list[tuple[str, dict]] = []
        result = asyncio.run(evaluate_answer(
            self.answer_id,
            self.conversation_id,
            metric_runner=self.fake_runner(calls),
        ))

        relevancy = next(metric for metric in result.metrics if metric.metric_name == "Answer Relevancy")
        self.assertEqual(relevancy.status, "completed")
        self.assertEqual(relevancy.score, 0.8)
        self.assertEqual(calls[1][0], "answer_relevancy")
        self.assertEqual(calls[1][1]["response"], "It is in Paris.")
        self.assertNotIn("reference", calls[1][1])

    def test_reference_metrics_receive_only_the_supplied_reference(self) -> None:
        self.save_snapshot()
        calls: list[tuple[str, dict]] = []
        reference = "The Eiffel Tower is located in Paris."
        result = asyncio.run(evaluate_answer(
            self.answer_id,
            self.conversation_id,
            reference_answer=reference,
            metric_runner=self.fake_runner(calls),
        ))

        self.assertTrue(result.reference_available)
        self.assertEqual(result.reference_answer, reference)
        for key in ("context_precision", "context_recall", "answer_correctness"):
            inputs = next(inputs for metric_key, inputs in calls if metric_key == key)
            self.assertEqual(inputs["reference"], reference)
        self.assertEqual(len(calls), 5)

    def test_reference_free_context_precision_runs_without_reference(self) -> None:
        self.save_snapshot()
        calls: list[tuple[str, dict]] = []
        result = asyncio.run(evaluate_answer(
            self.answer_id,
            self.conversation_id,
            metric_runner=self.fake_runner(calls),
        ))

        self.assertIsNone(result.overall_score)
        precision = next(item for item in result.metrics if item.metric_name == "Context Precision")
        self.assertEqual(precision.status, "completed")
        self.assertEqual(precision.score, 0.8)
        precision_inputs = next(inputs for key, inputs in calls if key == "context_precision")
        self.assertNotIn("reference", precision_inputs)
        for name in ("Context Recall", "Answer Correctness"):
            metric = next(item for item in result.metrics if item.metric_name == name)
            self.assertIsNone(metric.score)
            self.assertEqual(metric.status, "unavailable")
            self.assertIn("reference answer is required", metric.explanation)

    def test_empty_contexts_are_unavailable_for_context_metrics(self) -> None:
        self.save_snapshot(contexts=[])
        calls: list[tuple[str, dict]] = []
        result = asyncio.run(evaluate_answer(
            self.answer_id,
            self.conversation_id,
            reference_answer="The Eiffel Tower is located in Paris.",
            metric_runner=self.fake_runner(calls),
        ))

        for name in ("Faithfulness", "Context Precision", "Context Recall"):
            metric = next(item for item in result.metrics if item.metric_name == name)
            self.assertIsNone(metric.score)
            self.assertEqual(metric.status, "unavailable")
            self.assertIn("No retrieved contexts", metric.explanation)
        self.assertEqual({key for key, _ in calls}, {"answer_relevancy", "answer_correctness"})

    def test_invalid_evaluator_configuration_fails_run_without_zero_scores(self) -> None:
        self.save_snapshot()
        with self.assertRaises(EvaluatorConfigurationError):
            EvaluatorConfig.from_env({})

        with patch.dict(os.environ, {"RAGAS_GROQ_API_KEY": "", "GROQ_API_KEY": ""}):
            result = asyncio.run(evaluate_answer(self.answer_id, self.conversation_id))

        self.assertEqual(result.status, "failed")
        self.assertTrue(all(metric.status in {"failed", "unavailable"} for metric in result.metrics))
        self.assertTrue(all(metric.score is None for metric in result.metrics))
        self.assertEqual(list_evaluation_runs(self.answer_id, self.conversation_id)[0].status, "failed")
        self.assertIsNotNone(get_evaluation_result(result.evaluation_id))

    def test_ragas_score_metric_accepts_mocked_response(self) -> None:
        metric = FakeMetric(value=0.91)
        models = SimpleNamespace(llm=object(), embeddings=object())
        with patch("evaluation.evaluation_metrics.create_ragas_metric", return_value=metric):
            score, reason = asyncio.run(score_metric(
                "faithfulness",
                {"user_input": "question", "response": "answer", "retrieved_contexts": ["context"]},
                models=models,
            ))

        self.assertEqual(score, 0.91)
        self.assertEqual(reason, "mocked RAGAS explanation")
        self.assertEqual(metric.inputs["retrieved_contexts"], ["context"])

    def test_transient_provider_failure_retries_once_with_bounded_backoff(self) -> None:
        import httpx

        metric = SimpleNamespace(ascore=AsyncMock(side_effect=[
            httpx.ConnectError("private provider detail"),
            SimpleNamespace(value=0.82, reason=None),
        ]))
        models = SimpleNamespace(llm=object(), embeddings=object())
        with (
            patch("evaluation.evaluation_metrics.create_ragas_metric", return_value=metric),
            patch("evaluation.ragas_evaluator.asyncio.sleep", new=AsyncMock()) as sleep,
        ):
            score, _ = asyncio.run(score_metric("faithfulness", {"user_input": "q"}, models=models))

        self.assertEqual(score, 0.82)
        self.assertEqual(metric.ascore.await_count, 2)
        sleep.assert_awaited_once_with(0.4)

    def test_retry_after_header_is_respected_with_a_cap(self) -> None:
        rate_limit_type = type("RateLimitError", (Exception,), {})
        limited = rate_limit_type("limited")
        limited.response = SimpleNamespace(headers={"retry-after": "3"}, status_code=429)
        metric = SimpleNamespace(ascore=AsyncMock(side_effect=[limited, SimpleNamespace(value=0.7, reason=None)]))
        with (
            patch("evaluation.evaluation_metrics.create_ragas_metric", return_value=metric),
            patch("evaluation.ragas_evaluator.asyncio.sleep", new=AsyncMock()) as sleep,
        ):
            value, _ = asyncio.run(score_metric("faithfulness", {"user_input": "q"}, models=SimpleNamespace(llm=object(), embeddings=object())))
        self.assertEqual(value, 0.7)
        sleep.assert_awaited_once_with(3.0)

    def test_provider_errors_are_sanitized_and_actionable(self) -> None:
        from evaluation.ragas_evaluator import describe_evaluation_error
        from instructor.core.exceptions import FailedAttempt, InstructorRetryException
        import httpx

        connection_error = httpx.ConnectError("secret request content")
        # The provider message itself must never be copied into user-visible text.
        message = describe_evaluation_error(connection_error)
        self.assertEqual(message, "Evaluation provider is unreachable or timed out. Retry when connectivity is restored.")
        self.assertNotIn("secret request content", message)
        grouped = ExceptionGroup("provider call", [connection_error])
        self.assertEqual(describe_evaluation_error(grouped), message)
        schema_error = InstructorRetryException(
            "private failure text",
            n_attempts=2,
            total_usage=None,
            failed_attempts=[FailedAttempt(2, ValueError("private schema detail"))],
        )
        self.assertIn("invalid structured response", describe_evaluation_error(schema_error))
        rate_limit_type = type("RateLimitError", (Exception,), {})
        self.assertEqual(describe_evaluation_error(rate_limit_type()), "Evaluation temporarily rate limited. Retry later.")

    def test_pinned_ragas_metric_classes_accept_groq_compatible_evaluator(self) -> None:
        from instructor import Mode
        from ragas.embeddings.base import BaseRagasEmbedding

        class TestEmbeddings(BaseRagasEmbedding):
            def embed_text(self, text: str, **kwargs):
                return [0.0]

            async def aembed_text(self, text: str, **kwargs):
                return [0.0]

        async def build_and_check():
            with patch(
                "evaluation.ragas_evaluator.MatchingFastEmbedEmbeddings",
                return_value=TestEmbeddings(),
            ):
                models = await build_evaluator_models(EvaluatorConfig(groq_api_key="test-only"))
            try:
                self.assertIs(models.llm.client.mode, Mode.JSON_SCHEMA)
                self.assertEqual(models.llm.model_args["max_tokens"], 4096)
                self.assertEqual(models.llm.provider, "groq")
                from evaluation.evaluation_metrics import METRIC_DEFINITIONS, create_ragas_metric

                built = [
                    create_ragas_metric(item.key, llm=models.llm, embeddings=models.embeddings)
                    for item in METRIC_DEFINITIONS
                ]
                return [type(metric).__name__ for metric in built]
            finally:
                await models.client.close()

        names = asyncio.run(build_and_check())
        self.assertEqual(
            names,
            ["Faithfulness", "AnswerRelevancy", "ContextPrecisionWithoutReference", "ContextRecall", "AnswerCorrectness"],
        )

    def test_context_precision_uses_reference_variant_only_when_reference_is_supplied(self) -> None:
        from evaluation.evaluation_metrics import create_ragas_metric
        from instructor import Mode
        from openai import AsyncOpenAI
        from ragas.llms import llm_factory

        client = AsyncOpenAI(api_key="test-only", base_url="https://api.groq.com/openai/v1")
        try:
            llm = llm_factory("openai/gpt-oss-120b", provider="groq", client=client, mode=Mode.JSON_SCHEMA)
            reference_free = create_ragas_metric("context_precision", llm=llm, embeddings=object())
            with_reference = create_ragas_metric("context_precision", llm=llm, embeddings=object(), reference_available=True)
            self.assertEqual(type(reference_free).__name__, "ContextPrecisionWithoutReference")
            self.assertEqual(type(with_reference).__name__, "ContextPrecisionWithReference")
        finally:
            asyncio.run(client.close())

    def test_evaluator_requests_strict_json_schema_for_groq(self) -> None:
        from instructor import Mode
        from ragas.llms import llm_factory

        fake_client = SimpleNamespace(close=AsyncMock())
        llm = object()
        with (
            patch("evaluation.ragas_evaluator.MatchingFastEmbedEmbeddings", return_value=object()),
            patch("openai.AsyncOpenAI", return_value=fake_client) as openai_client,
            patch("ragas.llms.llm_factory", return_value=llm) as factory,
        ):
            models = asyncio.run(build_evaluator_models(EvaluatorConfig(groq_api_key="test-only")))

        self.assertIs(models.llm, llm)
        self.assertEqual(factory.call_args.kwargs["provider"], "groq")
        self.assertIs(factory.call_args.kwargs["mode"], Mode.JSON_SCHEMA)
        self.assertEqual(factory.call_args.kwargs["max_tokens"], 4096)
        self.assertEqual(factory.call_args.args[0], "openai/gpt-oss-120b")
        self.assertEqual(openai_client.call_args.kwargs["timeout"], 30.0)
        self.assertEqual(openai_client.call_args.kwargs["max_retries"], 0)

    def test_metric_failure_is_persisted_and_multiple_runs_do_not_overwrite(self) -> None:
        self.save_snapshot()
        first_calls: list[tuple[str, dict]] = []
        first = asyncio.run(evaluate_answer(
            self.answer_id,
            self.conversation_id,
            metric_runner=self.fake_runner(first_calls, fail={"faithfulness"}),
        ))
        second = asyncio.run(evaluate_answer(
            self.answer_id,
            self.conversation_id,
            metric_runner=self.fake_runner([]),
        ))

        self.assertEqual(first.status, "failed")
        self.assertIsNone(next(item for item in first.metrics if item.metric_name == "Faithfulness").score)
        self.assertEqual(second.status, "completed")
        self.assertNotEqual(first.evaluation_id, second.evaluation_id)
        self.assertEqual(get_evaluation_result(first.evaluation_id).status, "failed")
        self.assertEqual(get_evaluation_result(second.evaluation_id).status, "completed")
        self.assertEqual(len(list_evaluation_runs(self.answer_id, self.conversation_id)), 2)
        self.assertIsNotNone(get_answer_snapshot(self.answer_id, self.conversation_id))


if __name__ == "__main__":
    unittest.main()
