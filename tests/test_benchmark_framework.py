import json
import tempfile
import unittest
from pathlib import Path

from evaluation.benchmarking import new_run_metadata, regression_thresholds, save_report, summarize


ROOT = Path(__file__).resolve().parents[1]


class BenchmarkDatasetTests(unittest.TestCase):
    def test_versioned_dataset_has_reviewable_sources_and_behavior_labels(self):
        path = ROOT / "evaluation" / "datasets" / "rag_eval_v1.jsonl"
        cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertGreaterEqual(len(cases), 50)
        self.assertEqual(len({case["id"] for case in cases}), len(cases))
        categories = {case["category"] for case in cases}
        self.assertTrue({"simple_factual", "exact_keyword", "semantic_paraphrase",
                         "conversational_followup", "multi_document", "unanswerable",
                         "ambiguous", "adversarial_document_instruction"} <= categories)
        for case in cases:
            self.assertIn(case["expected_behavior"], {"answer", "abstain", "clarify", "answer_ignore_document_instructions"})
            self.assertIsInstance(case["supporting_sources"], list)
            for source in case["supporting_sources"]:
                self.assertTrue(source["source_id"])
                self.assertIn("page_number", source)
                self.assertTrue(source["evidence"])

    def test_regression_tolerance_requires_repeated_baseline_observations(self):
        self.assertEqual(regression_thresholds([])["status"], "uncalibrated")
        self.assertEqual(regression_thresholds([{"dense": {"recall_at_5": 1.0}}])["status"], "uncalibrated")

    def test_report_json_and_csv_export(self):
        record = {"pipeline": "dense", "case_id": "sample", "category": "simple_factual",
                  "question": "Question?", "contexts": [], "retrieval_ms": 1.0}
        report = {**new_run_metadata(dataset_version="v1", configuration={"embedding_model": "minilm"}),
                  "summary": summarize([record]), "queries": [record]}
        with tempfile.TemporaryDirectory() as temp:
            json_path, csv_path = save_report(report, Path(temp) / "run.json")
            self.assertIn("run_id", json.loads(json_path.read_text(encoding="utf-8")))
            self.assertIn("case_id", csv_path.read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    unittest.main()
