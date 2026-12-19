"""Shared helpers for reproducible benchmark artifacts and regression summaries."""
from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev
from typing import Any
from uuid import uuid4


ARTIFACT_DIR = Path(__file__).resolve().parent / "reports"


def comparison_status(records: list[dict[str, Any]], *, selected: int, total: int,
                      agentic: bool, ragas: bool,
                      judged_pipelines: set[str] | None = None) -> dict[str, str]:
    """Distinguish a complete comparison from a subset or provider failure."""
    names = {"A_dense": "dense", "B_hybrid": "hybrid_rrf",
             "C_hybrid_reranked": "hybrid_reranked"}
    if agentic:
        names["D_adaptive_agentic"] = "adaptive_agentic"
    judged = set(names.values()) if ragas and judged_pipelines is None else (judged_pipelines or set())
    status = {}
    for label, pipeline in names.items():
        rows = [row for row in records if row["pipeline"] == pipeline]
        if len(rows) != selected or any(row.get("error") for row in rows):
            status[label] = "incomplete_or_failed"
        elif pipeline in judged and (any(row.get("evaluation_error") for row in rows)
                        or any(not row.get("evaluation") for row in rows)
                        or any(metric.get("status") == "failed" for row in rows
                               for metric in row.get("evaluation", {}).values())):
            status[label] = "evaluation_incomplete_or_failed"
        else:
            status[label] = "measured_full_dataset" if selected == total else "measured_subset"
    if not agentic:
        status["D_adaptive_agentic"] = "not_run_requires_--agentic"
    return status


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)], 2)


def summarize(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for arm in sorted({item["pipeline"] for item in records}):
        subset = [item for item in records if item["pipeline"] == arm]
        latencies = [float(item["retrieval_ms"]) for item in subset]
        ranks = [item.get("expected_passage_rank") for item in subset]
        output[arm] = {
            "questions": len(subset),
            "hit_at_1": mean(rank == 1 for rank in ranks),
            "hit_at_5": mean(rank is not None and rank <= 5 for rank in ranks),
            "recall_at_5": mean(rank is not None and rank <= 5 for rank in ranks),
            "mrr_at_5": mean(1 / rank if rank and rank <= 5 else 0 for rank in ranks),
            "mean_retrieval_ms": round(mean(latencies), 2) if latencies else None,
            "p50_retrieval_ms": percentile(latencies, .50),
            "p95_retrieval_ms": percentile(latencies, .95),
            "no_result_count": sum(not item.get("contexts") for item in subset),
        }
        metric_names = sorted({key for item in subset for key in item.get("evaluation", {})})
        if metric_names:
            output[arm]["judge_metrics"] = {
                metric: {
                    "mean": mean(scores) if scores else None,
                    "completed": len(scores),
                    "failed": failed,
                    "unavailable": unavailable,
                }
                for metric in metric_names
                for scores, failed, unavailable in [(
                    [item["evaluation"][metric]["score"] for item in subset
                     if item["evaluation"][metric]["status"] == "completed"
                     and item["evaluation"][metric].get("score") is not None],
                    sum(item.get("evaluation", {}).get(metric, {}).get("status") == "failed" for item in subset),
                    sum(item.get("evaluation", {}).get(metric, {}).get("status") == "unavailable" for item in subset),
                )]
            }
    return output


def regression_thresholds(repeated_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Estimate observed baseline variation; never invent a tolerance from one run."""
    values = [item.get("dense", {}).get("recall_at_5") for item in repeated_summaries]
    values = [float(value) for value in values if isinstance(value, (int, float))]
    if len(values) < 2:
        return {"status": "uncalibrated", "runs_required": 2,
                "reason": "At least two independent baseline runs are required."}
    variation = stdev(values)
    return {"status": "observed", "baseline_runs": len(values),
            "baseline_recall_at_5_mean": mean(values),
            "baseline_recall_at_5_sample_stddev": variation,
            "recall_regression_tolerance": variation,
            "method": "One sample standard deviation of repeated baseline runs; review suite size and confidence before using as a gate."}


def save_report(report: dict[str, Any], output: Path | None = None) -> tuple[Path, Path]:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    path = output or ARTIFACT_DIR / "latest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    csv_path = path.with_suffix(".csv")
    columns = ["pipeline", "case_id", "category", "question", "expected_behavior", "supporting_source_ids",
               "retrieved_source_ids", "rank", "expected_passage_rank", "source_recall_at_5",
               "retrieval_ms", "rerank_ms", "generation_ms", "end_to_end_ms", "input_tokens", "output_tokens",
               "estimated_cost_usd", "retry_count", "selected_route", "routing_correct", "citation_correctness",
               "abstention_correct", "tool_call_success", "task_completed", "error", "answer",
               "faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness", "contexts"]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in report.get("queries", []):
            flattened={**row,"contexts":json.dumps(row.get("contexts",[]),ensure_ascii=False)}
            for metric in columns:
                if metric in {"faithfulness","answer_relevancy","context_precision","context_recall","answer_correctness"}:
                    flattened[metric]=row.get("evaluation",{}).get(metric,{}).get("score")
            writer.writerow(flattened)
    return path, csv_path


def new_run_metadata(*, dataset_version: str, configuration: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_id": str(uuid4()),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_version": dataset_version,
        "configuration": configuration,
        "versions": {
            "benchmark_schema": "1.0",
            "prompt": "rag-benchmark-v1",
            "generation_model": configuration.get("generation_model"),
            "judge_model": configuration.get("judge_model"),
            "embedding_model": configuration.get("embedding_model"),
            "retrieval_config": configuration.get("retrieval_config_version", "current"),
        },
    }
