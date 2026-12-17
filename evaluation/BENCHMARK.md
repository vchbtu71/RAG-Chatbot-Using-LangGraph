# Retrieval benchmark

The benchmark uses 50 question and reference pairs drawn from ten fictional manuals. The text is available in [benchmark_cases.json](benchmark_cases.json). Each source document contains five procedures, and the benchmark checks where the expected document appears among the first five retrieved passages.

| Pipeline | Hit@1 | Hit@5 | MRR@5 | Mean retrieval latency |
| --- | ---: | ---: | ---: | ---: |
| BGE dense search | 100% | 100% | 1.00 | 21.3 ms |
| BGE + BM25 + RRF + BGE reranker | 100% | 100% | 1.00 | 1,449.9 ms |

Both pipelines found every expected document in this run. The corpus is small and each document covers a distinct subject. The latency above includes first-use initialization and was measured with local Qdrant and CPU inference. Per-query ranks and timings are in [retrieval_results.json](retrieval_results.json).

One live Groq/RAGAS smoke question completed all five metrics for both pipelines. Each generation consumed 395 input tokens and 89 output tokens. That is about $0.00019 per generation using published GPT-OSS 120B standard token rates. The estimate excludes judge calls and any cached-input discounts. Both pipelines received 0.00 faithfulness, 0.90 answer relevancy, 1.00 context precision, 1.00 context recall and 0.98 answer correctness on this one question. [Groq model pricing](https://console.groq.com/docs/model/openai/gpt-oss-120b)

An end-to-end test uploaded two synthetic PDFs and returned the correct replacement intervals with two separate citations. The adaptive turn took 9.36 seconds and consumed 1,477 input tokens and 745 output tokens, or about $0.00102 at the same standard rates. The cited PDF page endpoint returned a rendered preview.

```powershell
$env:FASTEMBED_CACHE_PATH = ".data/models"
uv run python -m evaluation.benchmark --output .data/retrieval_results.json
uv run python -m evaluation.benchmark --ragas --output .data/ragas_results.json
```

The optional RAGAS run sends the synthetic passages, questions and references to the configured provider. It generates an answer for each pipeline, then records actual RAGAS scores, provider token counts, and estimated generation cost when model pricing is configured. It uses the same generator for both retrieval strategies. The default benchmark makes 100 generations plus judge calls when `--ragas` is enabled. Use `--limit` for a shorter run.
