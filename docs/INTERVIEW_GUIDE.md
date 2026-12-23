# ContextIQ interview guide

This guide describes the repository as implemented and locally verified on December 21, 2026. Distinguish unit-test evidence from hosted infrastructure behavior in interviews.

## 60-second project introduction

> I built ContextIQ, a multi-document question-answering workspace using FastAPI, React, Qdrant, and LangGraph. Uploaded documents are owner- and conversation-scoped, split page by page, and indexed as dense and sparse named vectors with source metadata. The query graph classifies intent, conditionally rewrites follow-ups, retrieves with hybrid search and Reciprocal Rank Fusion, optionally reranks, grades evidence, and validates citations and grounding before returning an answer. It supports tools, persistent conversation state, NDJSON execution events, answer snapshots for RAGAS, and opt-in privacy-filtered LangSmith telemetry. I keep the evaluation honest: a 61-case synthetic suite measured retrieval arms locally, while a full four-arm generated-answer comparison and several hosted recovery checks remain unverified. The app is deployed as a native Render API and Vercel frontend, without Docker.

## Five-minute technical walkthrough

1. **Request boundary and security.** The React client sends a session-authenticated request to FastAPI. The API resolves the conversation owner and allowed document scope server-side; request-supplied graph state cannot grant access. The same route can return JSON or factual NDJSON execution events.
2. **Ingestion.** An authenticated PDF upload is validated and acknowledged with HTTP 202. Existing background dispatch indexes per page. Text PDFs use PyMuPDF; image or textless-page OCR requires Tesseract. Chunks carry stable document/chunk IDs, original page/source/section and owner metadata. Dense and sparse named vectors are written to Qdrant, with cleanup on failed indexing. Hosted Render OCR is not verified because Tesseract is absent from its configured native runtime.
3. **Adaptive graph.** `classify_intent` routes document, general, clarification or supported tool requests. Document routes optionally rewrite a follow-up, retrieve dense and sparse candidates under owner/thread/document filters, fuse with RRF, optionally cross-encode, and grade context. Insufficient evidence spends bounded retries and then abstains. An answer is checked against retrieved evidence and citation IDs before finalization.
4. **Conversation and evaluation.** LangGraph state is checkpointed with SQLite locally or PostgreSQL when configured. Final answers keep exact context snapshots. RAGAS scores those snapshots asynchronously; it does not retrieve again. Evaluation storage and ordinary chat persistence have distinct lifecycle limitations documented in the architecture guide.
5. **Measurement and limits.** On the local synthetic corpus, A/B/C retrieval Recall@5 was 100.0%/98.3%/100.0%; C added about 166 ms mean retrieval latency versus B in the December 21 rerun. This is not evidence that the whole adaptive system improves answer quality. Full A/B/C/D generated-answer metrics, hosted LangSmith, PostgreSQL restart persistence, live Redis/Celery recovery, browser E2E, and hosted OCR remain open verification items.

## Technical questions and concise answers

### Advanced RAG and retrieval

**What does hybrid retrieval add?** Dense vectors retrieve semantic neighbors; sparse hashed term vectors help with exact words and identifiers. The two ranked lists are fused with RRF, which uses rank positions instead of assuming incomparable raw scores are calibrated.

**How does RRF work?** For a candidate, sum `1 / (k + rank)` across each retriever where it appears, then sort descending. The implementation deduplicates the same chunk across branches before reranking.

**Why rerank after retrieval?** A cross-encoder jointly scores query and candidate text and can improve ordering among a smaller candidate set. It costs additional inference time. The measured synthetic set restored B's lower Hit@1/Recall@5, but the reranked arm was slower and did not exceed A's Recall@5.

**What is query rewriting for?** It resolves references in conversational follow-ups and can generate a distinct query for an evidence retry. It should not run for every standalone question because that adds latency and can alter intent.

**How do you handle conflicting sources?** Present the disagreement with its source metadata and avoid asserting an unsupported winner. Current conflict handling depends on the model and retrieved evidence; it needs broader reviewed tests before claiming robust conflict resolution.

**How do you avoid irrelevant context?** A context grading node checks evidence sufficiency. The graph can retry within configured budgets, then abstain. This is a model judgment, not a formal proof.

### Agentic AI and LangGraph

**Why a graph instead of one chain?** Explicit state and conditional edges make routing, retrieval retry, grounding repair, tools and abstention observable and bounded. Simple general questions still take a direct route instead of forcing document retrieval.

**What is adaptive about the graph?** Classification selects a route; the document path only rewrites/retrieves when appropriate; evidence grading determines whether to answer, retry or abstain. Tool nodes run only on their selected, validated route.

**How are retries bounded?** Separate retrieval and generation retry budgets and an execution deadline constrain correction loops. A retry is not guaranteed to rescue provider errors; exhausted or failed paths return a safe error/abstention.

**Does the app expose chain of thought?** No. It emits factual lifecycle events such as node start/completion and tool status, not private reasoning text.

**How are tools secured?** The graph uses allowlisted routes and validates structured arguments (for example, calculator operations and stock symbols). Retrieved document content is treated as untrusted evidence, not instructions.

### Embeddings and vector databases

**What is stored in Qdrant?** A point has named dense and sparse vectors and metadata including owner, thread, document/chunk IDs, page, filename, section, embedding model and vector version. Search filters include authorized owner/thread and selected document IDs.

**How are duplicate IDs stable?** Chunk IDs are deterministically derived from document identity and chunk offset, allowing indexing replacement/cleanup to target the same logical passage. Document ownership and de-duplication are checked in the workspace catalog.

**Why keep a low-memory batch of one?** That is the configured constrained deployment default. Local embedding batch measurements are noisy and do not prove end-to-end or hosted speedup, so larger production batches are not assumed safer.

**What happens on partial indexing failure?** Existing points/passages are cleaned before retry/reindex and partial vectors are removed best-effort. A failed document is marked failed and retry requires retained original bytes; an expired/missing source must be re-uploaded.

### RAGAS and quality evaluation

**Which metrics are used?** Faithfulness, answer relevancy, context precision, context recall and answer correctness where a reference exists. The benchmark also records retrieval metrics such as Hit@1, Recall@5 and MRR@5.

**What makes evaluation reproducible?** Versioned cases, exact saved contexts, model/prompt/retrieval settings, JSON/CSV outputs, per-case data and explicit unavailable/error metric values. The benchmark uses an isolated local workspace/vector store.

**Are the evaluation results representative?** Not yet: the 61-case corpus is synthetic and not independently reviewed. A prior one-case RAGAS run is diagnostic only; the latest provider attempt did not complete successfully. Do not infer a broad accuracy gain.

**How would you validate an LLM judge?** Independently label a representative stratified sample, compare judge decisions by metric, quantify agreement/error by category, inspect disagreements, and report judge model/prompt/version. That work is future scope.

### Observability and memory

**What does LangSmith contain?** Tracing is opt-in and filtered to safe operational metadata; prompts, document content, answers and credentials are excluded. Hosted export is not currently verified because prior exports returned HTTP 403.

**How is memory persisted?** LangGraph uses a thread checkpointer: SQLite for local development and PostgreSQL when `DATABASE_URL` is configured. The PostgreSQL restart behavior has not been independently verified against a disposable service in the final run.

**How do you correlate evaluation and traces?** Answer snapshots retain a generation trace identifier and exact contexts so evaluation results can link back to local trace metadata. That correlation does not prove a remote LangSmith run exists.

### Backend, security, and system design

**How does document isolation work?** The API resolves the authenticated owner and thread before retrieval, preview, deletion or evaluation; Qdrant filters are defense in depth. Tests cover cross-user boundaries, but external deployment must still be checked with two sessions.

**How does streaming work?** The message endpoint emits NDJSON factual execution events and a final answer. On disconnect it stops buffering events and signals the graph to stop at its next progress callback; an in-flight provider request may finish first.

**Why not cache answers globally?** Answers can expose private evidence and vary by selected documents and configuration. Any cache must include authorization and document/configuration versions; avoid shared private-answer caching.

**What are the main operational bottlenecks?** Cold start, external model/provider latency, document parsing/OCR and reranking can dominate. The benchmark's local retrieval numbers are not hosted request or ingestion measurements. Render native OCR lacks Tesseract in the current configuration.

**How would you scale ingestion safely?** First measure queue wait, parse, embedding and upsert separately. Then provision a durable shared file store and dedicated bounded worker, use idempotent jobs, retries and ownership-safe status. A Redis URL alone is not a durable worker deployment.

### Scenario prompts

**A user asks a follow-up that retrieves the wrong pages. What do you inspect?** Check route and rewrite decision, selected document IDs, query embedding, dense/sparse ranks, RRF deduplication, reranker scores, context grade and page metadata. Reproduce against a labeled case before changing prompts or thresholds.

**A citation looks plausible but points to the wrong page. What is the likely fault domain?** Trace stable chunk ID through parser page assignment, persisted passage metadata, Qdrant payload, rerank preservation, structured citation ID validation, and preview endpoint page mapping. Test the original PDF page rather than trusting rendered text alone.

**Provider requests begin timing out. What do you do?** Use correlation IDs and factual node timings to identify where failures start, preserve bounded timeouts/retries, return a clear sanitized failure, and check provider quota/health. Avoid unbounded retries or pretending an incomplete answer succeeded.

**How do you deploy a breaking embedding model change?** Version collection/model metadata, build a separate index from retained originals, compare retrieval on a fixed labeled set, validate tenant filters, then cut over with a rollback collection. Do not silently mix dimensions/models in one index.

**What evidence would justify saying the system is better?** A same-cases, same-model, same-prompt controlled comparison across all arms, repeated runs, independent human review and calibrated judges, with quality, latency, tokens, failures and costs reported together.

## Resume bullets supported by current implementation

- Built a FastAPI and React multi-document RAG application with owner/thread-scoped Qdrant retrieval, stable source metadata, page-aware citations and authenticated document previews.
- Implemented a LangGraph adaptive workflow with intent routing, optional query rewriting, dense+sparse retrieval, RRF, optional cross-encoder reranking, evidence grading, bounded retries, grounding validation and abstention.
- Added versioned RAGAS evaluation over saved answer contexts with five metrics, a 61-case synthetic dataset, and reproducible local A/B/C retrieval benchmark reports.
- Added NDJSON execution events, optional privacy-filtered LangSmith telemetry, SQLite/PostgreSQL persistence paths, and frontend document, citation and evaluation interactions.
- Verified 144 backend tests (one PostgreSQL-dependent test skipped), 13 frontend tests, and a passing Vite production build. Local Qdrant/Groq acceptance and one real RAGAS answer diagnostic passed. The currently served Render API still lacks `/api/ready` and returned unrelated web citations for a selected-document hosted question, so hosted acceptance is blocked and is not claimed as production-ready.

Do not claim live OCR, hosted LangSmith tracing, PostgreSQL restart recovery, full four-arm benchmark superiority, or human-validated answer quality as completed results.

## Portfolio role assessment

| Target role | Assessment | Evidence and gap |
| --- | --- | --- |
| AI Engineer (fresher) | Good portfolio fit | Demonstrates retrieval, grounding, evaluation, Python APIs and measurable tests. Strengthen with a human-reviewed dataset and a live deployment walkthrough. |
| GenAI Engineer (fresher) | Good portfolio fit | Shows LLM orchestration, tools, citations, memory and operational safeguards. Be ready to explain provider failure, token/cost limitations and judge reliability. |
| Agentic AI Engineer (fresher) | Promising but needs careful qualification | LangGraph has explicit adaptive routing, bounded evidence correction and tool paths. Full controlled A/B/C/D quality evidence and hosted trace verification remain missing. |

Overall, this is a credible demonstration project for entry-level interviews when claims are scoped to the evidence above. It is not independently certified or fully production-verified.
