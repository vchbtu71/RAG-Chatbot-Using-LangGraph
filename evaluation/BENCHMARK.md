# Retrieval benchmark

Run: 50 question/reference pairs from ten synthetic manuals in `benchmark_cases.json`, same local Qdrant corpus, current BGE-small embeddings and deterministic hashed-token sparse vectors. Runtime: this Windows development host, Qdrant local, CPU inference. Each arm uses the same questions and indexed documents. These results are retrieval-only: no answer generation, RAGAS judge calls, token consumption, or API cost is included.

| Retrieval arm | Document Hit@1 | Document Hit@5 | MRR@5 | Expected passage in top 5 | Mean latency | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense-only, top 5 | 100% | 100% | 1.00 | 100% | 15.2 ms | 14.7 ms | 19.1 ms |
| Dense + sparse + RRF, top 20 per branch | 98% | 100% | 0.99 | 100% | 16.3 ms | 15.3 ms | 24.5 ms |
| Dense + sparse + RRF + cross-encoder, 20 candidates to 5 | 100% | 100% | 1.00 | 100% | 872.3 ms | 792.8 ms | 837.9 ms |

The reranked arm used cached `BAAI/bge-reranker-base` on CPU. Its mean cross-encoder stage was 856.8 ms. The mean includes a cold first inference, so it is higher than p95. Production defaults to the much smaller `Xenova/ms-marco-MiniLM-L-6-v2`; that specific model was not cached here and these timings must not be presented as MiniLM timings. The sparse leg used the default deterministic hashed-token BM25-compatible encoder with Qdrant's IDF modifier. The optional FastEmbed `Qdrant/bm25` model was not downloaded because this environment could not resolve Hugging Face (`getaddrinfo failed`).

No universal relevance threshold is enabled. The scores are from one small synthetic corpus and do not calibrate a threshold for other corpora. Dense-only already found all expected passages in this particular set; hybrid RRF had one lower document Hit@1; reranking restored Hit@1 but substantially increased CPU latency. These measurements do not demonstrate a general quality improvement or hosted Render performance.

`retrieval_results.json` contains all query-level ranks, expected-passage hits, measured stage latencies, actual retrieval mode and indexed contexts. Run the benchmark again with:

```powershell
uv run python -m evaluation.benchmark --limit 50 --output evaluation/retrieval_results.json --reranker-model BAAI/bge-reranker-base
```

The benchmark can run a separate BGE-base embedding experiment using `--embedding-model BAAI/bge-base-en-v1.5`. BGE-base has 768 dimensions and must use a fresh, versioned benchmark collection. It was not measured in the run above because no local weights were cached and network access was unavailable. To test the configured smaller reranker, use the default `--reranker-model Xenova/ms-marco-MiniLM-L-6-v2` after its model weights are available locally.

The optional `--ragas` mode additionally generates answers and calls the configured RAGAS judge. That measures a different pipeline, consumes provider tokens, and can incur cost; results are written per question only when this flag is explicitly supplied.
