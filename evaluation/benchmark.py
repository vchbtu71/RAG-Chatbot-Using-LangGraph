"""Run with python -m evaluation.benchmark [--ragas] [--limit N] [--output result.json]."""
import argparse
import asyncio
import json
import os
import statistics
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ragas",action="store_true",help="Also generate answers and call the configured RAGAS judge.")
    parser.add_argument("--limit",type=int,choices=range(1,251),default=50,metavar="1–250")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--embedding-model",choices=("BAAI/bge-small-en-v1.5","BAAI/bge-base-en-v1.5"),
                        default="BAAI/bge-small-en-v1.5",help="Versioned dense model for this isolated run.")
    parser.add_argument("--reranker-model",choices=("Xenova/ms-marco-MiniLM-L-6-v2","BAAI/bge-reranker-base"),
                        default="Xenova/ms-marco-MiniLM-L-6-v2")
    args = parser.parse_args()
    load_dotenv()
    os.environ.setdefault("FASTEMBED_CACHE_PATH",str(Path(__file__).resolve().parents[1]/".data"/"models"))
    cases = json.loads(Path(__file__).with_name("benchmark_cases.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as temp:
        # Never insert synthetic documents into a deployed collection or existing chat.
        os.environ.update(CONTEXTIQ_DATA=temp,QDRANT_URL="",REDIS_URL="",DATABASE_URL="",
                          CHECKPOINT_DB=str(Path(temp)/"graph.db"),EVALUATION_DB_PATH=str(Path(temp)/"eval.db"),
                          RETRIEVAL_DENSE_MODEL=args.embedding_model,
                          RETRIEVAL_RERANKER_MODEL=args.reranker_model)
        from workspace import db,initialize
        from document_index import ensure_collection,index_document,search,vectors,sparse_model,HashedBM25Sparse
        initialize()
        thread = str(uuid4())
        with db() as conn:
            conn.execute("INSERT INTO users(id) VALUES ('benchmark')")
            conn.execute("INSERT INTO threads(id,owner,title,created) VALUES (?,'benchmark','Benchmark',0)",(thread,))
        questions = []
        try:
            for case in cases:
                doc = str(uuid4())
                content = case["title"]+"\n"+"\n".join(item["reference"] for item in case["items"])
                with db() as conn:
                    conn.execute("INSERT INTO docs(id,thread,filename,status,original,created) VALUES (?,?,?,'queued',?,0)",
                                 (doc,thread,case["title"]+".txt",content.encode()))
                index_document(doc)
                with db() as conn:
                    row = conn.execute("SELECT status,error FROM docs WHERE id=?",(doc,)).fetchone()
                    if row["status"] != "ready":
                        raise RuntimeError(row["error"])
                questions.extend((doc,item) for item in case["items"])
            records = []
            for doc,item in questions[:args.limit]:
                for name in ("dense","hybrid_rrf","hybrid_reranked"):
                    started = time.perf_counter()
                    hits = search(thread,item["question"],user_id="benchmark",basic=name=="dense",
                                  rerank=False if name=="hybrid_rrf" else (True if name=="hybrid_reranked" else None))
                    rank = next((i for i,h in enumerate(hits,1) if h["metadata"]["document_id"]==doc),None)
                    expected=item["reference"].casefold()
                    passage_rank=next((i for i,h in enumerate(hits,1) if expected in h["content"].casefold()),None)
                    details=hits[0]["metadata"] if hits else {}
                    report = {"pipeline":name,"question":item["question"],"rank":rank,
                              "effective_pipeline":details.get("retrieval_pipeline","no_results"),
                              "expected_passage_rank":passage_rank,
                              "retrieval_ms":round(1000*(time.perf_counter()-started),1),
                              "dense_ms":details.get("dense_latency_ms"),"sparse_ms":details.get("sparse_latency_ms"),
                              "rerank_ms":details.get("rerank_latency_ms"),"contexts":hits,
                              "embedding_model":args.embedding_model,"chunk_size":1000,"chunk_overlap":160,
                              "dense_top_k":5 if name=="dense" else 20,
                              "candidate_k":20 if name!="dense" else 5,"final_k":5}
                    if args.ragas:
                        report["_inputs"] = (item,hits)
                    records.append(report)
            if args.ragas:
                asyncio.run(score_answers(thread,records))
            summary = {}
            for name in ("dense","hybrid_rrf","hybrid_reranked"):
                subset = [r for r in records if r["pipeline"]==name]
                latencies=sorted(r["retrieval_ms"] for r in subset)
                summary[name] = {"questions":len(subset),"hit_at_1":statistics.mean(r["rank"]==1 for r in subset),
                    "hit_at_5":statistics.mean(bool(r["rank"]) for r in subset),
                    "mrr_at_5":statistics.mean(1/r["rank"] if r["rank"] else 0 for r in subset),
                    "expected_passage_hit_at_5":statistics.mean(bool(r["expected_passage_rank"]) for r in subset),
                    "mean_retrieval_ms":round(statistics.mean(latencies),1),
                    "p50_retrieval_ms":latencies[len(latencies)//2],
                    "p95_retrieval_ms":latencies[min(len(latencies)-1,int(0.95*len(latencies)))],
                    "no_result_count":sum(not r["contexts"] for r in subset),
                    "mean_dense_ms":round(statistics.mean(r["dense_ms"] or 0 for r in subset),1),
                    "mean_sparse_ms":round(statistics.mean(r["sparse_ms"] or 0 for r in subset),1),
                    "mean_rerank_ms":round(statistics.mean(r["rerank_ms"] or 0 for r in subset),1),
                    "effective_modes":{mode:sum(r["effective_pipeline"]==mode for r in subset)
                                       for mode in sorted({r["effective_pipeline"] for r in subset})}}
                if args.ragas:
                    metrics = {}
                    for report in subset:
                        for metric, value in report.get("evaluation",{}).items():
                            scores = metrics.setdefault(metric,[])
                            if value["status"] == "completed":
                                scores.append(value["score"])
                    summary[name]["ragas"] = {name:{"mean":statistics.mean(scores) if scores else None,
                                                  "completed":len(scores)} for name,scores in metrics.items()}
            result = {"corpus":"Synthetic workspace manuals", "configuration":{
                "embedding_model":args.embedding_model,"chunk_size":1000,"chunk_overlap":160,
                "dense_baseline_top_k":5,"hybrid_dense_top_k":20,"hybrid_sparse_top_k":20,
                "rrf_k":60,"candidate_k":20,"final_k":5,
                "reranker":args.reranker_model,
                "sparse_encoder":"hashed_bm25_compatible" if isinstance(sparse_model(),HashedBM25Sparse)
                    else "fastembed_qdrant_bm25"},
                "summary":summary,"queries":records}
            if args.output:
                args.output.write_text(json.dumps(result,indent=2),encoding="utf-8")
            print(json.dumps(summary,indent=2))
        finally:
            vectors().close()
            ensure_collection.cache_clear()


async def score_answers(thread, records):
    from evaluation.ragas_evaluator import EvaluatorConfig, build_evaluator_models
    config = EvaluatorConfig.from_env()
    models = await build_evaluator_models(config)
    try:
        for report in records:
            item,hits = report.pop("_inputs")
            try:
                await score_answer(thread,item,hits,report,models)
            except Exception as exc:
                report["error"] = type(exc).__name__
    finally:
        await models.client.close()


async def score_answer(thread,item,hits,report,models):
    from langchain_core.callbacks import UsageMetadataCallbackHandler
    from evaluation.evaluation_service import evaluate_answer
    from evaluation.persistence import save_answer_snapshot
    from evaluation.schemas import RetrievedContext
    from langgraph_rag_backend import MODELS,ask
    meter = UsageMetadataCallbackHandler()
    started = time.perf_counter()
    config = {"configurable":{"model":MODELS[0]},"callbacks":[meter]}
    answer = ask(config,"Answer from the supplied passages in one sentence. Cite the passage number in square brackets.",
                 {"question":item["question"],"passages":{i:h["content"] for i,h in enumerate(hits,1)}})
    report["answer"] = answer
    report["generation_ms"] = round(1000*(time.perf_counter()-started),1)
    report["usage"] = meter.usage_metadata
    prices = json.loads(os.getenv("MODEL_PRICES_JSON","{}")).get(MODELS[0])
    report["estimated_cost_usd"] = sum((m["input_tokens"]*prices[0]+m["output_tokens"]*prices[1])/1e6
                                         for m in meter.usage_metadata.values()) if prices and meter.usage_metadata else None
    snap = save_answer_snapshot(answer_id=str(uuid4()),conversation_id=thread,question=item["question"],
                                answer=answer,contexts=[RetrievedContext(**h) for h in hits])
    result = await evaluate_answer(snap.answer_id,thread,item["reference"],models=models)
    report["evaluation"] = {m.metric_name:{"status":m.status,"score":m.score} for m in result.metrics}


if __name__ == "__main__":
    main()
