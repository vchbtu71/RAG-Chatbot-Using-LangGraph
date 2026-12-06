from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from evaluation.capture import capture_for_latest_answer
from evaluation.persistence import (
    create_evaluation_run,
    get_answer_snapshot,
    list_evaluation_runs,
    save_answer_snapshot,
    save_evaluation_result,
    update_evaluation_run,
)
from evaluation.schemas import EvaluationResult, RetrievedContext


class EvaluationCaptureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.previous_db_path = os.environ.get("EVALUATION_DB_PATH")
        os.environ["EVALUATION_DB_PATH"] = str(Path(self.tempdir.name) / "evaluation.db")

    def tearDown(self) -> None:
        if self.previous_db_path is None:
            os.environ.pop("EVALUATION_DB_PATH", None)
        else:
            os.environ["EVALUATION_DB_PATH"] = self.previous_db_path
        self.tempdir.cleanup()

    def test_capture_uses_rag_result_from_latest_graph_turn(self) -> None:
        tool_payload = {
            "query": "What is the policy?",
            "context": ["Source: handbook.pdf\nThe policy says X."],
            "metadata": [{"source_file": "handbook.pdf", "page": 3, "score": 0.82}],
            "source_files": ["handbook.pdf"],
        }
        messages = [
            HumanMessage(content="Old question"),
            AIMessage(content="Old answer", id="old-answer"),
            HumanMessage(content="What is the policy?"),
            ToolMessage(content=json.dumps(tool_payload), tool_call_id="rag-call", name="rag_tool"),
            AIMessage(content="It says X.", id="selected-answer"),
        ]

        answer, contexts = capture_for_latest_answer(messages)

        self.assertEqual(answer.id, "selected-answer")
        self.assertEqual(len(contexts), 1)
        self.assertEqual(contexts[0].content, tool_payload["context"][0])
        self.assertEqual(contexts[0].metadata, tool_payload["metadata"][0])

    def test_snapshots_and_multiple_run_statuses_persist(self) -> None:
        context = RetrievedContext(
            content="Source: handbook.pdf\nThe policy says X.",
            metadata={"source_file": "handbook.pdf", "page": 3},
        )
        save_answer_snapshot(
            answer_id="answer-1",
            conversation_id="conversation-1",
            question="What is the policy?",
            answer="It says X.",
            contexts=[context],
        )

        first_run = create_evaluation_run("answer-1", "conversation-1")
        second_run = create_evaluation_run("answer-1", "conversation-1")
        update_evaluation_run(first_run.evaluation_id, "running")
        for run, status, error in (
            (first_run, "completed", None),
            (second_run, "failed", "Evaluator unavailable"),
        ):
            now = datetime.now(timezone.utc)
            save_evaluation_result(EvaluationResult(
                evaluation_id=run.evaluation_id,
                answer_id=run.answer_id,
                conversation_id=run.conversation_id,
                status=status,
                reference_available=False,
                metrics=[],
                created_at=run.created_at,
                updated_at=now,
                error=error,
            ))

        snapshot = get_answer_snapshot("answer-1", "conversation-1")
        runs = list_evaluation_runs("answer-1", "conversation-1")

        self.assertEqual(snapshot.contexts[0].content, context.content)
        self.assertEqual([run.status for run in runs], ["completed", "failed"])
        self.assertEqual(len({run.evaluation_id for run in runs}), 2)
        self.assertEqual(runs[1].error, "Evaluator unavailable")
        self.assertIsNone(get_answer_snapshot("answer-1", "another-conversation"))


if __name__ == "__main__":
    unittest.main()
