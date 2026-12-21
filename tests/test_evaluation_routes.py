from __future__ import annotations

import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from evaluation.persistence import (
    create_evaluation_run,
    get_evaluation_run,
    get_evaluation_result,
    save_answer_snapshot,
    save_evaluation_result,
)
from evaluation.routes import router
from evaluation.schemas import (
    EvaluationResult,
    MetricResult,
    RetrievedContext,
)


class EvaluationRouteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.previous_db_path = os.environ.get("EVALUATION_DB_PATH")
        os.environ["EVALUATION_DB_PATH"] = str(Path(self.tempdir.name) / "evaluation.db")
        self.app = FastAPI()
        self.app.include_router(router)
        self.client = TestClient(self.app)
        self.conversation_id = "conversation-api-1"
        self.other_conversation_id = "conversation-api-2"
        self.answer_id = "answer-api-1"
        self.save_answer(self.answer_id, self.conversation_id)

    def tearDown(self) -> None:
        self.client.close()
        if self.previous_db_path is None:
            os.environ.pop("EVALUATION_DB_PATH", None)
        else:
            os.environ["EVALUATION_DB_PATH"] = self.previous_db_path
        self.tempdir.cleanup()

    @staticmethod
    def save_answer(answer_id: str, conversation_id: str) -> None:
        save_answer_snapshot(
            answer_id=answer_id,
            conversation_id=conversation_id,
            question="What does the document say?",
            answer="It says an answer.",
            contexts=[RetrievedContext(content="Exact stored context", metadata={"page": 1})],
        )

    @staticmethod
    def finish_run(answer_id: str, conversation_id: str, *, status: str = "completed"):
        run = create_evaluation_run(answer_id, conversation_id)
        metrics = [
            MetricResult(
                metric_name=name,
                score=0.8 if status == "completed" else None,
                status="completed" if status == "completed" else "failed",
                explanation="Mocked evaluation detail.",
                evaluated_at=datetime.now(timezone.utc),
            )
            for name in (
                "Faithfulness",
                "Answer Relevancy",
                "Context Precision",
                "Context Recall",
                "Answer Correctness",
            )
        ]
        save_evaluation_result(EvaluationResult(
            evaluation_id=run.evaluation_id,
            answer_id=answer_id,
            conversation_id=conversation_id,
            status=status,
            reference_available=True,
            reference_answer="Supplied reference.",
            overall_score=0.8 if status == "completed" else None,
            metrics=metrics,
            created_at=run.created_at,
            updated_at=datetime.now(timezone.utc),
            error=None if status == "completed" else "Evaluation failed.",
        ))
        return run

    def test_starting_evaluation_returns_pending_run(self) -> None:
        with patch("evaluation.routes._execute_evaluation", new=AsyncMock()):
            response = self.client.post(
                "/api/evaluation/run",
                json={
                    "answer_id": self.answer_id,
                    "conversation_id": self.conversation_id,
                    "reference_answer": "Supplied reference.",
                },
            )

        self.assertEqual(response.status_code, 202)
        body = response.json()
        self.assertEqual(body["status"], "pending")
        self.assertEqual(body["answer_id"], self.answer_id)
        run = get_evaluation_run(body["evaluation_id"])
        self.assertEqual(run.status, "pending")

    def test_fetching_pending_evaluation_status(self) -> None:
        run = create_evaluation_run(self.answer_id, self.conversation_id)
        response = self.client.get(f"/api/evaluation/{run.evaluation_id}")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "pending")
        self.assertEqual(response.json()["metrics"], [])

    def test_fetching_evaluation_details_returns_five_metrics(self) -> None:
        run = self.finish_run(self.answer_id, self.conversation_id)
        response = self.client.get(f"/api/evaluation/{run.evaluation_id}")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["evaluation_id"], run.evaluation_id)
        self.assertEqual(body["status"], "completed")
        self.assertTrue(body["reference_available"])
        self.assertEqual(body["overall_score"], 0.8)
        self.assertEqual(len(body["metrics"]), 5)
        self.assertEqual(body["metrics"][0]["explanation"], "Mocked evaluation detail.")
        self.assertEqual(body["reference_answer"], "Supplied reference.")

    def test_fetching_answer_snapshot_returns_captured_contexts(self) -> None:
        response = self.client.get(
            f"/api/evaluation/answer/{self.answer_id}/snapshot",
            params={"conversation_id": self.conversation_id},
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["answer_id"], self.answer_id)
        self.assertEqual(body["conversation_id"], self.conversation_id)
        self.assertEqual(body["contexts"][0]["content"], "Exact stored context")

    def test_snapshot_endpoint_rejects_wrong_conversation(self) -> None:
        response = self.client.get(
            f"/api/evaluation/answer/{self.answer_id}/snapshot",
            params={"conversation_id": self.other_conversation_id},
        )
        self.assertEqual(response.status_code, 404)

    def test_full_evaluation_api_workflow_uses_saved_answer_and_keeps_runs_separate(self) -> None:
        with (
            patch(
                "evaluation.evaluation_service.build_evaluator_models",
                new=AsyncMock(return_value=SimpleNamespace(client=None)),
            ),
            patch(
                "evaluation.evaluation_service.score_metric",
                new=AsyncMock(return_value=(0.73, None)),
            ),
        ):
            first_response = self.client.post(
                "/api/evaluation/run",
                json={
                    "answer_id": self.answer_id,
                    "conversation_id": self.conversation_id,
                    "reference_answer": "Trusted expected answer.",
                },
            )
            second_response = self.client.post(
                "/api/evaluation/run",
                json={"answer_id": self.answer_id, "conversation_id": self.conversation_id},
            )

        self.assertEqual(first_response.status_code, 202)
        self.assertEqual(second_response.status_code, 202)
        first_id = first_response.json()["evaluation_id"]
        second_id = second_response.json()["evaluation_id"]
        self.assertNotEqual(first_id, second_id)

        first = self.client.get(f"/api/evaluation/{first_id}").json()
        second = self.client.get(f"/api/evaluation/{second_id}").json()
        self.assertEqual(first["answer_id"], self.answer_id)
        self.assertEqual(first["conversation_id"], self.conversation_id)
        self.assertEqual(first["status"], "completed")
        self.assertEqual(len(first["metrics"]), 5)
        self.assertEqual(first["metrics"][0]["score"], 0.73)
        self.assertEqual(first["reference_answer"], "Trusted expected answer.")
        self.assertFalse(second["reference_available"])
        self.assertIsNone(second["reference_answer"])
        history = self.client.get(f"/api/evaluation/history/{self.answer_id}").json()
        self.assertEqual({item["evaluation_id"] for item in history}, {first_id, second_id})

    def test_fetching_answer_specific_history(self) -> None:
        self.finish_run(self.answer_id, self.conversation_id)
        self.finish_run(self.answer_id, self.conversation_id)
        response = self.client.get(f"/api/evaluation/history/{self.answer_id}")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()), 2)
        self.assertEqual({run["answer_id"] for run in response.json()}, {self.answer_id})

    def test_fetching_conversation_history_includes_all_answers(self) -> None:
        other_answer_id = "answer-api-2"
        self.save_answer(other_answer_id, self.conversation_id)
        self.finish_run(self.answer_id, self.conversation_id)
        self.finish_run(other_answer_id, self.conversation_id)
        response = self.client.get(f"/api/evaluation/conversation/{self.conversation_id}")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()), 2)
        self.assertEqual(
            {run["answer_id"] for run in response.json()},
            {self.answer_id, other_answer_id},
        )

    def test_invalid_answer_id_returns_404(self) -> None:
        response = self.client.post(
            "/api/evaluation/run",
            json={"answer_id": "missing-answer", "conversation_id": self.conversation_id},
        )
        self.assertEqual(response.status_code, 404)

    def test_benchmark_summary_and_csv_export_are_served_from_fixed_report_path(self) -> None:
        report = Path(self.tempdir.name) / "latest.json"
        report.write_text('{"run_id":"local-run","summary":{}}', encoding="utf-8")
        report.with_suffix(".csv").write_text("pipeline,case_id\ndense,sample\n", encoding="utf-8")
        with patch("evaluation.routes._REPORT", report):
            summary = self.client.get("/api/evaluation/benchmarks/latest")
            exported = self.client.get("/api/evaluation/benchmarks/export.csv")
        self.assertEqual(summary.status_code, 200)
        self.assertEqual(summary.json()["run_id"], "local-run")
        self.assertEqual(exported.status_code, 200)
        self.assertIn("dense,sample", exported.text)

    def test_benchmark_dashboard_reports_missing_run_without_fake_data(self) -> None:
        with patch("evaluation.routes._REPORT", Path(self.tempdir.name) / "missing.json"):
            response = self.client.get("/api/evaluation/benchmarks/latest")
        self.assertEqual(response.status_code, 404)

    def test_invalid_conversation_id_returns_404(self) -> None:
        response = self.client.post(
            "/api/evaluation/run",
            json={"answer_id": self.answer_id, "conversation_id": "missing-conversation"},
        )
        self.assertEqual(response.status_code, 404)

    def test_answer_conversation_mismatch_returns_404(self) -> None:
        self.save_answer("answer-api-other-conversation", self.other_conversation_id)
        response = self.client.post(
            "/api/evaluation/run",
            json={"answer_id": self.answer_id, "conversation_id": self.other_conversation_id},
        )
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "Answer not found for the specified conversation.")

    def test_duplicate_active_evaluation_request_reuses_existing_run(self) -> None:
        with patch("evaluation.routes._execute_evaluation", new=AsyncMock()) as execute:
            first = self.client.post(
                "/api/evaluation/run",
                json={"answer_id": self.answer_id, "conversation_id": self.conversation_id},
            ).json()
            second = self.client.post(
                "/api/evaluation/run",
                json={"answer_id": self.answer_id, "conversation_id": self.conversation_id},
            ).json()

        self.assertEqual(first["evaluation_id"], second["evaluation_id"])
        self.assertEqual(execute.await_count, 1)
        history = self.client.get(f"/api/evaluation/history/{self.answer_id}").json()
        self.assertEqual(len(history), 1)

    def test_completed_evaluation_allows_a_new_reference_run(self) -> None:
        with patch("evaluation.routes._execute_evaluation", new=AsyncMock()):
            first = self.client.post("/api/evaluation/run", json={
                "answer_id": self.answer_id,
                "conversation_id": self.conversation_id,
            }).json()
            # Finish the original row so a trusted reference can start a distinct run.
            run = get_evaluation_run(first["evaluation_id"])
            from evaluation.persistence import save_evaluation_result
            save_evaluation_result(EvaluationResult(
                evaluation_id=run.evaluation_id,
                answer_id=run.answer_id,
                conversation_id=run.conversation_id,
                status="completed",
                reference_available=False,
                metrics=[],
                created_at=run.created_at,
                updated_at=datetime.now(timezone.utc),
            ))
            second = self.client.post("/api/evaluation/run", json={
                "answer_id": self.answer_id,
                "conversation_id": self.conversation_id,
                "reference_answer": "Trusted reference answer.",
            }).json()
        self.assertNotEqual(first["evaluation_id"], second["evaluation_id"])

    def test_unexpected_background_failure_is_sanitized_and_persisted(self) -> None:
        with patch(
            "evaluation.evaluation_service.evaluate_answer",
            new=AsyncMock(side_effect=RuntimeError("secret traceback details")),
        ):
            started = self.client.post(
                "/api/evaluation/run",
                json={"answer_id": self.answer_id, "conversation_id": self.conversation_id},
            )

        self.assertEqual(started.status_code, 202)
        evaluation_id = started.json()["evaluation_id"]
        run = get_evaluation_run(evaluation_id)
        result = get_evaluation_result(evaluation_id)
        self.assertEqual(run.status, "failed")
        self.assertEqual(result.status, "failed")
        self.assertEqual(len(result.metrics), 5)
        self.assertTrue(all(metric.score is None for metric in result.metrics))
        detail_response = self.client.get(f"/api/evaluation/{evaluation_id}")
        self.assertEqual(detail_response.json()["status"], "failed")
        self.assertNotIn("secret traceback details", detail_response.text)


if __name__ == "__main__":
    unittest.main()
