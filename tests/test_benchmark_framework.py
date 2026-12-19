import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from evaluation.benchmark import _citation_correctness, _metric_report
from evaluation.benchmarking import comparison_status, new_run_metadata, regression_thresholds, save_report, summarize


ROOT = Path(__file__).resolve().parents[1]


class BenchmarkDatasetTests(unittest.TestCase):
    def test_document_case_requires_a_valid_citation_from_retrieved_evidence(self):
        item = {"expected_route": "document"}
        evidence = [{"content": "The incident commander approves emergency patches."}]
        self.assertFalse(_citation_correctness(item, "documents", evidence, set()))
        self.assertTrue(_citation_correctness(item, "documents", evidence, {"1"}))
        self.assertFalse(_citation_correctness(item, "documents", evidence, {"2"}))
        self.assertFalse(_citation_correctness(item, "general", evidence, {"1"}))

    def test_non_source_answer_does_not_require_citation_but_rejects_fabricated_ids(self):
        item = {"expected_route": "calculator"}
        self.assertTrue(_citation_correctness(item, "calculator", [], set()))
        self.assertFalse(_citation_correctness(item, "calculator", [], {"1"}))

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

    def test_comparison_status_does_not_call_failed_agentic_run_measured(self):
        rows = [{"pipeline": pipeline} for pipeline in ("dense", "hybrid_rrf", "hybrid_reranked")]
        rows.append({"pipeline": "adaptive_agentic", "error": "RateLimitError"})
        status = comparison_status(rows, selected=1, total=61, agentic=True, ragas=False)
        self.assertEqual(status["A_dense"], "measured_subset")
        self.assertEqual(status["D_adaptive_agentic"], "incomplete_or_failed")

    def test_ragas_failure_prevents_full_dataset_claim(self):
        rows = [{"pipeline": pipeline, "evaluation": {"faithfulness": {"status": "failed", "score": None}}}
                for pipeline in ("dense", "hybrid_rrf", "hybrid_reranked")]
        status = comparison_status(rows, selected=1, total=1, agentic=False, ragas=True)
        self.assertEqual(status["A_dense"], "evaluation_incomplete_or_failed")

    def test_only_selected_ragas_arm_requires_judge_result(self):
        rows = [{"pipeline": pipeline} for pipeline in ("dense", "hybrid_rrf", "hybrid_reranked")]
        rows.append({"pipeline": "adaptive_agentic", "evaluation": {
            "faithfulness": {"status": "completed", "score": 1.0}}})
        status = comparison_status(rows, selected=1, total=61, agentic=True, ragas=True,
                                   judged_pipelines={"adaptive_agentic"})
        self.assertEqual(status["A_dense"], "measured_subset")
        self.assertEqual(status["D_adaptive_agentic"], "measured_subset")

    def test_ragas_display_names_export_under_stable_metric_keys(self):
        metrics = _metric_report([SimpleNamespace(metric_name="Answer Relevancy",
                                                  status="completed", score=0.9)])
        self.assertEqual(metrics["answer_relevancy"]["score"], 0.9)
        record = {"pipeline":"adaptive_agentic","case_id":"sample","category":"simple_factual",
                  "question":"Question?","contexts":[],"evaluation":metrics}
        with tempfile.TemporaryDirectory() as temp:
            _, csv_path = save_report({"queries":[record]},Path(temp)/"run.json")
            import csv
            with csv_path.open(encoding="utf-8-sig",newline="") as stream:
                self.assertEqual(next(csv.DictReader(stream))["answer_relevancy"],"0.9")


if __name__ == "__main__":
    unittest.main()
