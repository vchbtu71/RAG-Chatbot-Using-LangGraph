# Reproducible RAG benchmark

## Dataset

`datasets/rag_eval_v1.jsonl` is the versioned 61-case suite. It has 30 simple factual questions, 10 exact-keyword cases, 10 semantic paraphrases, 5 conversational follow-ups with history, 2 multi-document comparisons, 1 unanswerable, 1 ambiguous, 1 adversarial document instruction and 1 calculator-tool case. The first 50 fact records derive from the ten synthetic policy manuals in `benchmark_cases.json`; added cases have explicit expected behavior and source evidence. `page_number: null` is intentional: these fixtures are plain text manuals, not PDFs. The evaluation does not invent page numbers.

`datasets/human_review_template.csv` selects ten representative cases. It is an annotation form, not completed human-review data. Human agreement and judge reliability are therefore still unmeasured. Before describing the cases as human-reviewed, complete the template with an independent reviewer and retain the filled file with the benchmark run.

## Run it

The runner creates an isolated temporary workspace and local Qdrant corpus. Workspace-dependent modules are imported only after the temporary path is set, so it does not read or write production Qdrant, the user's documents, local app workspace, or chat history. The default run compares A dense baseline, B dense+sparse RRF, and C hybrid plus reranking over the same dataset and model/index configuration. It writes JSON and CSV to `evaluation/reports/latest.json` and `latest.csv`; the authenticated evaluation panel reads those files for the comparison dashboard.

```powershell
.\.venv\Scripts\python.exe -m evaluation.benchmark --limit 250 --baseline-repeats 2
npm --prefix frontend run build
```

To run the real adaptive LangGraph arm D and incur generation API usage:

```powershell
.\.venv\Scripts\python.exe -m evaluation.benchmark --limit 250 --agentic
```

To also generate A/B/C answers with the same configured Groq model and score all generated answers using the configured RAGAS judge:

```powershell
.\.venv\Scripts\python.exe -m evaluation.benchmark --limit 250 --agentic --ragas --baseline-repeats 2
```

For quota-limited providers, run a small explicit slice and choose the judged arms. `--offset` is a zero-based case index, and `--limit` is the number of cases from that index. Each slice is a separate report; do not average slice means or label a subset as the full 61-case comparison. The runner prints case and judge progress, stops after a provider rate limit or first judge failure, and writes incomplete runs outside `latest.json` unless `--output` is given. One judged answer has a 120-second default timeout, configurable with `--judge-timeout-seconds`.

```powershell
$env:RAGAS_GROQ_MODEL = "openai/gpt-oss-20b" # evaluator only; answer generation remains 120B
.\.venv\Scripts\python.exe -u -m evaluation.benchmark --offset 0 --limit 1 --agentic --ragas --ragas-arms adaptive_agentic --output .data/agentic-sample.json
```

`--agentic-model openai/gpt-oss-20b` can select the smaller generation model for adaptive arm D when the larger model's quota is unavailable. The selected D model is stored separately as `agentic_generation_model`; A/B/C generation still uses the configured primary model. Results from D with a different model must be reported separately and are not a controlled same-model comparison. API errors and failed routes remain recorded as failures; they are not replaced with synthetic successful answers.

The generation and judge modes make external API requests and may incur provider charges. They are opt-in. They capture the exact per-arm contexts in `AnswerSnapshot` before RAGAS scoring; RAGAS evaluation does not re-run retrieval. Per-metric failures/unavailable results are retained explicitly. Price estimates remain null unless `MODEL_PRICES_JSON` contains the configured model's input/output price per million tokens.

The runner records dataset version, generation/judge/embedding model IDs, prompt version, chunk size/overlap, top-k, candidate count, RRF constant, sparse encoder, reranker, rank results, stage latencies, contexts and (when generation runs) tokens, cost, retries, routing, citation, abstention, tool and task results. A run without `--agentic` clearly marks D as not run. The current dataset has no web/stock tool cases; tool-call success is therefore null unless a case actually invokes a tool.

## Actual local retrieval-only measurement

Measured on this Windows development host with local Qdrant, cached BGE-small dense embeddings, hashed BM25-compatible sparse vectors and cached local cross-encoder. The run was `python -m evaluation.benchmark --limit 61 --baseline-repeats 2 --output evaluation/reports/latest.json`. It used 61 cases, of which 58 have labeled supporting passages; unanswerable, ambiguous and calculator cases are excluded from retrieval Recall@5/MRR denominators. Results are from this synthetic corpus only.

| Arm | Document Hit@1 | Recall@5 | MRR@5 | Mean retrieval | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Dense baseline | 98.3% | 100.0% | 0.991 | 31.2 ms | 24.3 ms | 61.2 ms |
| B · Hybrid + RRF | 96.6% | 98.3% | 0.974 | 32.7 ms | 26.4 ms | 70.0 ms |
| C · Hybrid + reranking | 98.3% | 100.0% | 0.991 | 284.3 ms | 254.8 ms | 419.8 ms |

Recall@5 is the per-query fraction of labeled source documents found within the first five chunks; MRR@5 uses the first relevant document's rank. Expected-passage Hit@5 is separately retained in each query record. Multi-document questions therefore receive partial recall when only one of their supporting sources is returned.

Two dense baseline runs observed Recall@5 100% both times; sample standard deviation is 0.0. This gives a *provisional observed tolerance of zero* for this tiny synthetic set, not a statistically robust universal regression gate. Increase suite size and repeat across content/configuration changes before using it as a release threshold. Reranking improved Hit@1 over B on this set, but did not improve Recall@5 over A and added 249.1 ms mean reranking time in this run. No general improvement is claimed.

The checked-in JSON/CSV report is the machine-readable record for this run, including per-query retrieved metadata. These are local retrieval measurements, not Render latency. No generation, RAGAS judging, token/cost, tool, route, citation, abstention or task-completion results are claimed by this retrieval-only run.

On 2026-12-19, the first synthetic case was rerun after fixing a citation-format failure: D answered with the incident commander and valid `[1]`, with 3,015.1 ms end-to-end, 3,706 input tokens, 403 output tokens, no retries, and task completion. The available 20B judge completed all five metrics for this case: faithfulness 1.0, answer relevancy 0.9214, context precision 1.0, context recall 1.0, and answer correctness 0.7194. This is **one case**, not a 61-case D score or evidence of general improvement. Earlier 120B judge timeout and 20B rate-limit failures are superseded by this successful retry for the sample only. The [JSON](reports/agentic_smoke_2026-12-19.json) and [CSV](reports/agentic_smoke_2026-12-19.csv) preserve the successful sample. No full RAGAS aggregate or D improvement is claimed.

The 61-case retrieval report remains `reports/latest.json` and powers the dashboard. A full generated A/B/C/D plus five-metric RAGAS comparison requires substantially more provider calls than this account had available in the observed quota window. Resume with explicit slices after quota resets or with sufficient provider capacity, then compare the same cases under the same generation and judge settings. The ten-case human review template still needs an independent human reviewer; AI self-review cannot establish human agreement.

## Interpretation and extensions

- Dense retrieval finds semantic neighbors in embedding space.
- Sparse retrieval ranks shared terms using a BM25-compatible hashed-token representation and Qdrant IDF.
- Reciprocal Rank Fusion combines dense and sparse *rank positions* so scores from different retrievers do not need to share a scale.
- A cross-encoder reads each query/candidate pair jointly and reorders fused candidates; the extra inference time is measured separately.
- Agentic RAG adds query routing, query rewriting, evidence grading, bounded retries, tools, answer generation and grounding checks. It must be measured with `--agentic`, not inferred from retrieval-only scores.

Use `--dataset PATH`, `--limit N`, `--embedding-model BAAI/bge-base-en-v1.5`, `--reranker-model ...`, `--baseline-repeats N`, `--agentic`, `--ragas`, and `--output PATH` to reproduce or vary a run. Embedding changes use the runner's isolated fresh collection; they do not migrate production vectors. Keep dataset, model, prompt and retrieval settings identical when comparing arms. For a small manual pull-request check, run `--limit 10`; there is deliberately no CI/CD workflow in this project.

## Current-scope completion and future evaluation work

The evaluation framework is considered complete for the current project scope. It retains the versioned 61-case dataset, four configurations (dense, hybrid RRF, hybrid plus reranking, adaptive agentic), five RAGAS metrics, operational and retrieval metrics, persisted answer snapshots, JSON/CSV reporting, dashboard, and passing framework tests. No unmeasured scores or accuracy improvements are claimed.

The following items are future scope rather than current acceptance requirements:

- Build an independently reviewed 100-case evaluation dataset when sufficient representative source material is available.
- Broaden multi-document, ambiguous, unanswerable, and adversarial question coverage.
- Complete independent human evaluation using the review template and report agreement.
- Run and publish a full four-arm comparative benchmark with consistent dataset, generation model, prompts, and retrieval settings.
- Validate LLM-as-a-judge reliability against independent human annotations and report judge failures and metric availability.

Existing smoke and retrieval reports are retained as the measurements they are; they are not substitutes for the future full comparison or human validation.

## Final verification rerun (December 21, 2026)

The following second full local A/B/C retrieval run completed in this review. It used the same 61-case synthetic suite and 58 cases with relevance labels, on the local Windows host with local Qdrant, cached dense model and cached cross-encoder. The historical `reports/latest.json` values above are a separate run; do not combine run means.

Reproduction command:

```powershell
uv run python -m evaluation.benchmark --limit 61 --baseline-repeats 2 --output .data/final-review-benchmark.json
```

The runner also wrote `.data/final-review-benchmark.csv`. These outputs are local ignored artifacts and were not committed. Results from the completed JSON report:

| Arm | Hit@1 | Recall@5 | MRR@5 | Mean retrieval | p50 | p95 | Dense | Sparse | Rerank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Dense | 98.3% | 100.0% | 0.9914 | 21.0 ms | 19.5 ms | 25.8 ms | 11.5 ms | n/a | n/a |
| B · Hybrid + RRF | 96.6% | 98.3% | 0.9741 | 21.0 ms | 19.3 ms | 27.7 ms | 11.6 ms | 1.3 ms | n/a |
| C · Hybrid + reranking | 98.3% | 100.0% | 0.9914 | 186.9 ms | 175.2 ms | 259.2 ms | 12.0 ms | 1.2 ms | 165.8 ms |

On this run, C restored A's top-rank/Recall@5 values relative to B, and added about 165.9 ms mean retrieval time over B. The small synthetic set does not establish a robust production speedup or general answer-quality improvement. These retrieval-only values do not measure faithfulness, answer relevancy, context precision/recall, citation correctness, routing, task completion, generation tokens or generation cost.

An explicit one-case D + RAGAS attempt on this date did not complete a successful adaptive answer: the provider returned an API error and the runner recorded an incomplete run. Metrics produced against its fallback/clarification result are not treated as quality scores. A prior December 19 one-case smoke report remains a diagnostic only; neither is a full A/B/C/D comparison. Therefore no full four-arm benchmark or aggregate D quality claim is available.

## Live single-answer RAGAS diagnostic (December 21, 2026)

After fixing a live route defect where the intent model sent an ordinary question about an explicitly selected PDF to web search, a provider-backed local acceptance run used the configured Qdrant and Groq services with `docs/assets/citation-demo.pdf`. The uploaded two-page PDF reached `ready` and had two indexed chunks. The explicit fiscal-2025 question used the documents route; dense=2, sparse=2, RRF=2, reranked=2, context candidates=2, accepted contexts=2. Grounding validation succeeded and the returned citations named `northstar-annual-report.pdf`, pages 2 and 1. The stored answer snapshot was used for this RAGAS evaluation; retrieval was not repeated.

| Metric | Actual single-answer score | Status |
| --- | ---: | --- |
| Faithfulness | 1.0 | completed |
| Answer Relevancy | 0.990586 | completed |
| Context Precision | 0.9999999999 | completed |
| Context Recall | 1.0 | completed |
| Answer Correctness | 0.641282 | completed |

This is one real answer scored by the configured RAGAS judge. It is a diagnostic only, not an aggregate score, four-arm comparison, measured improvement, or estimate of general system quality. The preceding pre-fix attempt used unrelated web results for the selected-document question; its document-context metrics were zero and that result is not included above.

The post-push hosted smoke is not a benchmark result: the public Render API accepted an isolated upload and chat, but the deployed answer used web results rather than the selected PDF and did not return the current retrieval metadata fields. Its evaluation start was accepted but completion was not verified. Do not combine hosted output with the local diagnostic above.
