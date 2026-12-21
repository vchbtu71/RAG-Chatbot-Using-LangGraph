from __future__ import annotations

import importlib
import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

import evaluation.persistence as persistence
from evaluation.routes import router
from evaluation.schemas import EvaluationResult, MetricResult, RetrievedContext


class EvaluationPersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tempdir.name) / "evaluation.db")
        self.previous_db_path = os.environ.get("EVALUATION_DB_PATH")
        os.environ["EVALUATION_DB_PATH"] = self.db_path
        self.conversation_id = "conversation-persistence-1"
        self.answer_id = "answer-persistence-1"
        persistence.save_answer_snapshot(
            answer_id=self.answer_id,
            conversation_id=self.conversation_id,
            question="What is in this document?",
            answer="The document says hello.",
            contexts=[RetrievedContext(content="Exact source context", metadata={"page": 4})],
            grounding_valid=True,
            grounding_status="verified",
            selected_route="documents",
            selected_document_ids=["doc-persistence-1","doc-persistence-2"],
            retrieval_status="retrieved",
            retrieval_counts={"dense":3,"sparse":2,"rrf":3,"reranked":2,"context_accepted":2},
        )

    def tearDown(self) -> None:
        if self.previous_db_path is None:
            os.environ.pop("EVALUATION_DB_PATH", None)
        else:
            os.environ["EVALUATION_DB_PATH"] = self.previous_db_path
        self.tempdir.cleanup()

    def create_final_run(
        self,
        answer_id: str,
        conversation_id: str,
        *,
        scores: list[float | None] | None = None,
        reference_answer: str | None = "Supplied reference.",
        metrics: list[MetricResult] | None = None,
    ):
        run = persistence.create_evaluation_run(answer_id, conversation_id)
        persistence.update_evaluation_run(run.evaluation_id, "running")
        now = datetime.now(timezone.utc)
        if metrics is None:
            score_values = scores or [0.9, 0.8, 0.7, 0.6, 0.5]
            metrics = [
                MetricResult(
                    metric_name=name,
                    score=score,
                    status="unavailable" if score is None else "completed",
                    explanation="Unavailable in this run." if score is None else "Persisted metric result.",
                    evaluated_at=now,
                )
                for name, score in zip(
                    ("Faithfulness", "Answer Relevancy", "Context Precision", "Context Recall", "Answer Correctness"),
                    score_values,
                )
            ]
        result = EvaluationResult(
            evaluation_id=run.evaluation_id,
            answer_id=answer_id,
            conversation_id=conversation_id,
            status="completed",
            reference_available=reference_answer is not None,
            reference_answer=reference_answer,
            overall_score=None,
            metrics=metrics,
            created_at=run.created_at,
            updated_at=now,
        )
        persistence.save_evaluation_result(result)
        return run, result

    def test_database_initialization_is_idempotent(self) -> None:
        persistence.initialize_evaluation_store()
        persistence.initialize_evaluation_store()
        with closing(sqlite3.connect(self.db_path)) as connection, connection:
            tables = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
        self.assertTrue({"answer_snapshots", "evaluation_runs", "evaluation_results"}.issubset(tables))

    def test_grounding_result_is_persisted_with_the_answer_snapshot(self) -> None:
        restored = persistence.get_answer_snapshot(self.answer_id, self.conversation_id)
        self.assertIs(restored.grounding_valid, True)
        self.assertEqual(restored.grounding_status,"verified")

    def test_retrieval_route_status_and_stage_counts_persist_with_exact_contexts(self) -> None:
        restored = persistence.get_answer_snapshot(self.answer_id,self.conversation_id)
        self.assertEqual(restored.selected_route,"documents")
        self.assertEqual(restored.retrieval_status,"retrieved")
        self.assertEqual(restored.retrieval_counts["dense"],3)
        self.assertEqual(restored.retrieval_counts["context_accepted"],2)
        self.assertEqual(restored.selected_document_ids,["doc-persistence-1","doc-persistence-2"])
        self.assertEqual(restored.contexts[0].content,"Exact source context")

    def test_result_and_reference_persist_after_connection_reopen(self) -> None:
        run, original = self.create_final_run(self.answer_id, self.conversation_id)
        restored = persistence.get_evaluation_result(run.evaluation_id)
        restored_run = persistence.get_evaluation_run(run.evaluation_id)

        self.assertEqual(restored.reference_answer, "Supplied reference.")
        self.assertEqual(restored.metrics[0].score, original.metrics[0].score)
        self.assertEqual(restored.updated_at, original.updated_at)
        self.assertEqual(restored_run.status, "completed")
        self.assertEqual(restored_run.updated_at, original.updated_at)

    def test_multiple_runs_for_one_answer_keep_independent_metric_results(self) -> None:
        first, _ = self.create_final_run(self.answer_id, self.conversation_id, scores=[0.1] * 5)
        second, _ = self.create_final_run(self.answer_id, self.conversation_id, scores=[0.9] * 5)

        self.assertEqual(persistence.get_evaluation_result(first.evaluation_id).metrics[0].score, 0.1)
        self.assertEqual(persistence.get_evaluation_result(second.evaluation_id).metrics[0].score, 0.9)
        self.assertEqual(len(persistence.list_evaluation_runs_for_answer(self.answer_id)), 2)

    def test_answer_history_and_conversation_history_keep_relationships(self) -> None:
        second_answer = "answer-persistence-2"
        persistence.save_answer_snapshot(
            answer_id=second_answer,
            conversation_id=self.conversation_id,
            question="Another question?",
            answer="Another answer.",
            contexts=[],
        )
        first_run, _ = self.create_final_run(self.answer_id, self.conversation_id)
        second_run, _ = self.create_final_run(self.answer_id, self.conversation_id)
        other_answer_run, _ = self.create_final_run(second_answer, self.conversation_id)

        self.assertEqual(
            {run.evaluation_id for run in persistence.list_evaluation_runs_for_answer(self.answer_id)},
            {first_run.evaluation_id, second_run.evaluation_id},
        )
        self.assertEqual(
            {run.evaluation_id for run in persistence.list_evaluation_runs_for_conversation(self.conversation_id)},
            {first_run.evaluation_id, second_run.evaluation_id, other_answer_run.evaluation_id},
        )

    def test_completed_results_are_available_after_app_recreation(self) -> None:
        run, result = self.create_final_run(self.answer_id, self.conversation_id)
        first_app = FastAPI()
        first_app.include_router(router)
        first_client = TestClient(first_app)
        first_client.close()

        # A new app/client uses fresh SQLite connections and reads the same file.
        second_app = FastAPI()
        second_app.include_router(router)
        with TestClient(second_app) as client:
            response = client.get(f"/api/evaluation/{run.evaluation_id}")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "completed")
        self.assertEqual(response.json()["reference_available"], True)
        self.assertEqual(response.json()["metrics"][0]["score"], result.metrics[0].score)

    def test_interrupted_pending_and_running_runs_are_not_reported_completed(self) -> None:
        pending = persistence.create_evaluation_run(self.answer_id, self.conversation_id)
        running = persistence.create_evaluation_run(self.answer_id, self.conversation_id)
        persistence.update_evaluation_run(running.evaluation_id, "running")

        # Re-importing persistence simulates a new backend process reading the same DB.
        module = importlib.reload(persistence)
        self.assertEqual(module.get_evaluation_run(pending.evaluation_id).status, "pending")
        self.assertEqual(module.get_evaluation_run(running.evaluation_id).status, "running")
        self.assertIsNone(module.get_evaluation_result(pending.evaluation_id))
        self.assertIsNone(module.get_evaluation_result(running.evaluation_id))

    def test_unavailable_metrics_keep_null_scores_after_persistence(self) -> None:
        unavailable = MetricResult(
            metric_name="Context Recall",
            score=None,
            status="unavailable",
            explanation="A reference answer was not supplied.",
            evaluated_at=datetime.now(timezone.utc),
        )
        run, _ = self.create_final_run(
            self.answer_id,
            self.conversation_id,
            metrics=[unavailable],
            reference_answer=None,
        )

        restored = persistence.get_evaluation_result(run.evaluation_id)
        self.assertIsNone(restored.metrics[0].score)
        self.assertEqual(restored.metrics[0].status, "unavailable")

    def test_result_ids_must_match_run_and_existing_result_cannot_be_overwritten(self) -> None:
        run, result = self.create_final_run(self.answer_id, self.conversation_id)
        wrong_pair = result.model_copy(update={"conversation_id": "other-conversation"})
        with self.assertRaises(ValueError):
            persistence.save_evaluation_result(wrong_pair)
        with self.assertRaises(ValueError):
            persistence.save_evaluation_result(result)
        self.assertEqual(persistence.get_evaluation_result(run.evaluation_id).metrics[0].score, 0.9)

    def test_completed_run_cannot_be_regressed_to_running(self) -> None:
        run, _ = self.create_final_run(self.answer_id, self.conversation_id)
        with self.assertRaises(ValueError):
            persistence.update_evaluation_run(run.evaluation_id, "running")
        self.assertEqual(persistence.get_evaluation_run(run.evaluation_id).status, "completed")

    def test_phase2_database_schema_initializes_without_losing_snapshots(self) -> None:
        legacy_path = str(Path(self.tempdir.name) / "legacy-evaluation.db")
        legacy_contexts = json.dumps([{"content": "old captured context", "metadata": {"page": 1}}])
        with closing(sqlite3.connect(legacy_path)) as connection, connection:
            connection.executescript(
                """
                CREATE TABLE answer_snapshots (
                    answer_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    contexts_json TEXT NOT NULL,
                    captured_at TEXT NOT NULL,
                    UNIQUE (conversation_id, answer_id)
                );
                CREATE TABLE evaluation_runs (
                    evaluation_id TEXT PRIMARY KEY,
                    answer_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'completed', 'failed')),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    error TEXT,
                    FOREIGN KEY (conversation_id, answer_id)
                        REFERENCES answer_snapshots (conversation_id, answer_id)
                );
                """
            )
            connection.execute(
                "INSERT INTO answer_snapshots VALUES (?, ?, ?, ?, ?, ?)",
                ("legacy-answer", "legacy-conversation", "old question", "old answer", legacy_contexts, datetime.now(timezone.utc).isoformat()),
            )

        os.environ["EVALUATION_DB_PATH"] = legacy_path
        persistence.initialize_evaluation_store()
        restored = persistence.get_answer_snapshot("legacy-answer", "legacy-conversation")
        with closing(sqlite3.connect(legacy_path)) as connection, connection:
            results_table_exists = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='evaluation_results'"
            ).fetchone() is not None

        self.assertEqual(restored.contexts[0].content, "old captured context")
        self.assertIsNone(restored.grounding_valid)
        self.assertEqual(restored.selected_document_ids,[])
        self.assertEqual(restored.retrieved_chunk_count,1)
        self.assertTrue(results_table_exists)


if __name__ == "__main__":
    unittest.main()
