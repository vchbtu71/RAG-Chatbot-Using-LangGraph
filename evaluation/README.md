# How RAGAS evaluation works in this project

This folder evaluates a saved chatbot answer. It does not run retrieval again
or generate a replacement answer. The evaluation uses the question, answer,
and retrieved context snapshot captured for that answer.

For a document question, LangGraph passes a clear standalone query through or
uses schema-validated structured output to resolve a contextual follow-up.
The API saves the final retrieval attempt's exact passages and their document,
chunk, page, source, branch-rank, score and latency metadata with the answer ID.
Evaluation reads that snapshot without querying Qdrant.

The [retrieval benchmark](BENCHMARK.md) compares dense-only, hybrid RRF and
hybrid plus cross-encoder reranking on the same labeled questions. It also
supports a separate BGE-base embedding experiment; that model does not replace
the production BGE-small model without a paired result and versioned reindex.

## Where to look in the code

- `evaluation_metrics.py` describes the five metrics and maps each internal
  metric key to its RAGAS 0.4.4 implementation.
- `evaluation_service.py` loads the saved snapshot, prepares each metric's
  inputs, skips metrics whose required data is missing, and stores results.
- `ragas_evaluator.py` configures the evaluation-only Groq LLM and embeddings,
  calls the selected RAGAS metric, and rejects invalid non-finite scores.
- `persistence.py` stores each run independently, including status and metric
  results. `routes.py` exposes the saved results through the API.

## The five metrics

| Metric | What it checks | Data supplied to RAGAS | When unavailable |
| --- | --- | --- | --- |
| Faithfulness | Whether claims in the generated answer are supported by retrieved context. | `user_input`, `response`, `retrieved_contexts` | No captured contexts. |
| Answer Relevancy | Whether the answer addresses the user's question. RAGAS uses embeddings to compare the answer with question(s) inferred from it. | `user_input`, `response` | It can run without a reference answer or contexts; evaluator/configuration failures are recorded as failed. |
| Context Precision | Whether relevant retrieved chunks are ranked above irrelevant ones, judged against the reference. | `user_input`, `reference`, `retrieved_contexts` | No reference answer or no captured contexts. |
| Context Recall | Whether the retrieved chunks contain information required by the reference answer. | `user_input`, `reference`, `retrieved_contexts` | No reference answer or no captured contexts. |
| Answer Correctness | How closely the generated answer agrees with the supplied reference, using semantic similarity and factual comparison. | `user_input`, `response`, `reference` | No reference answer. |

The trusted `reference` is optional user input for that evaluation run. The
system never creates one from the generated answer. Without it, the three
reference-dependent metrics return `score: null` and `status: unavailable`;
they are not zero scores.

## One evaluation run, step by step

1. The API creates a new persistent run with `pending` status.
2. The service loads the stored snapshot by both answer ID and conversation
   ID, then marks the run `running`.
3. For each metric in `METRIC_DEFINITIONS`, the service checks its declared
   requirements. Missing requirements produce an unavailable result.
4. `_metric_inputs(...)` in `evaluation_service.py` creates the input fields
   shown in the table above. Context text comes from the saved snapshot; no
   vector search occurs here.
5. `score_metric(...)` in `ragas_evaluator.py` creates the RAGAS metric via
   `create_ragas_metric(...)` and awaits its `ascore(...)` call.
6. A successful metric has a numeric score between 0 and 1 and `completed`
   status. A thrown metric error has `score: null` and `failed` status. The
   run is `failed` if any metric failed; missing-reference metrics alone do
   not fail the run.
7. The service persists this run's reference answer, metric results, and
   timestamps. A later evaluation creates another run and does not replace it.

The overall score is intentionally present only when all five metrics have
completed numeric scores. That prevents a partial average from looking like a
complete evaluation.

## Explaining score interpretation

Scores are RAGAS estimates, not guarantees of truth. A low Answer Relevancy
score can mean the response does not directly address the question, or that
the model judged its meaning as weakly aligned. Review the question and answer
alongside the score. A high Faithfulness score means the evaluator found
answer claims supported by the captured contexts; it does not independently
prove the source document is correct.

For a meaningful comparison, ask one focused question, inspect its retrieved
contexts, and provide a trusted reference answer when you want to score
Context Precision, Context Recall, and Answer Correctness.

## Reproducible benchmark and regression suite

`datasets/rag_eval_v1.jsonl` contains 61 labeled cases with categories,
conversation history, expected behavior and source evidence. The benchmark
indexes the deterministic synthetic manuals in a temporary local workspace
and compares dense baseline (A), hybrid RRF (B), hybrid plus reranker (C),
and—only with `--agentic`—the real adaptive LangGraph workflow (D). Dataset,
generation model and shared settings are recorded in each JSON artifact.
Each generated arm stores the exact contexts passed to the answer stage before
RAGAS evaluates it. Failed judge setup, failed metrics and unavailable metrics
remain distinguishable.

```powershell
.\.venv\Scripts\python.exe -m evaluation.benchmark --limit 250 --baseline-repeats 2
.\.venv\Scripts\python.exe -m evaluation.benchmark --limit 250 --agentic --ragas --baseline-repeats 2
```

Generation and judge modes call external model APIs and may incur cost. Price
estimates are reported only when `MODEL_PRICES_JSON` supplies per-million
token rates. The JSON report preserves per-query retrieval contexts, metadata,
scores and failures; CSV flattens those query results for spreadsheet review.
The signed-in app's evaluation panel exposes the latest saved JSON summary and
downloads the CSV. `--baseline-repeats` measures dense retrieval variation;
one run deliberately reports an uncalibrated threshold. Repeated small-suite
variation is provisional and should not be treated as a statistically stable
release gate.

Human judge reliability is not yet validated. The ten-case
`datasets/human_review_template.csv` is intentionally blank; complete it with
an independent human review before reporting agreement. Benchmark fixtures
are synthetic text manuals and do not contain real PDF page numbers. A
2026-12-19 one-case Agentic smoke run completed with a valid citation; all five
RAGAS metrics completed with the 20B judge. This is a one-case observation,
not a full benchmark or evidence of general improvement. See
[BENCHMARK.md](BENCHMARK.md) for exact results, limitations and reproduction
details. The 61-case D/RAGAS comparison remains unmeasured.
