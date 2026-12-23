# ContextIQ final architecture and verification record

**Review date:** December 21, 2026
**Scope:** portfolio project implementation and local verification. This is not a production-readiness attestation.

## System architecture

```mermaid
flowchart LR
  U[Browser: React + Vite] -->|session-authenticated HTTP / NDJSON| API[FastAPI]
  API --> AUTH[Session, rate-limit, conversation ownership]
  API --> ING[Async document indexing]
  ING --> DB[(Workspace database)]
  ING --> VEC[(Qdrant named dense + sparse vectors)]
  API --> LG[Adaptive LangGraph]
  LG -->|authorized dense and sparse search| VEC
  LG --> DB
  LG --> LLM[Groq chat / structured output]
  LG --> TOOLS[Allowlisted calculator, Tavily, stock]
  API --> SNAP[(Answer snapshots + evaluation runs)]
  SNAP --> RAGAS[RAGAS metric evaluation]
  LG -. optional safe metadata .-> LS[LangSmith]
  API --> UI[Actual execution events and grounded answer]
```

The browser does not hold provider credentials. It gets a server-issued bearer for a personal workspace, sends authorized API calls, and consumes NDJSON node/activity and final-answer events. FastAPI validates session and conversation ownership before graph execution or document operations. The API sends the graph a server-derived user, thread, selected model and document scope.

### Original dense baseline versus upgraded graph

The repository does not retain the historical original source revision as a separately executable application. The benchmark's **A dense baseline** is the reproducible proxy: dense retrieval with top five and no sparse fusion or reranking. It uses the same synthetic corpus and current document/index code. Do not describe this as a byte-for-byte benchmark of an unavailable historical commit.

| Dense-only baseline proxy (A) | Adaptive Agentic RAG implementation |
| --- | --- |
| Dense query embedding and top-k semantic search. | Structured route classification for document, resume, general, clarification, calculator, stock and web requests. |
| No sparse branch, RRF or cross-encoder in A. | Document route conditionally rewrites follow-ups/retries; runs dense + sparse retrieval, RRF, optional reranking and context grading. |
| One retrieval result list; no evidence loop. | Bounded evidence retrieval retries; answer generation; citation/grounding validation; one of evidence refresh, answer repair or abstention, subject to configured budgets/deadline. |
| No tool routing. | Allowlisted external tools are route-specific; tool failures are returned as sanitized factual status. |
| No per-thread graph state in the retrieval-only benchmark arm. | LangGraph checkpointer stores conversation state per thread; SQLite locally, PostgreSQL checkpointer when configured. |

The comparison is not fully controlled for end-to-end quality: the current full benchmark measured retrieval A/B/C only; adaptive generation and all five metrics were not completed on the same 61 cases.

## Document ingestion workflow

1. The authenticated `POST /api/threads/{thread_id}/documents` endpoint validates the extension and size, sanitizes the filename, stores the original bytes on the owner-scoped document record and returns HTTP 202 with a document ID.
2. In-process FastAPI `BackgroundTasks` dispatch indexing by default. If `REDIS_URL` is configured, the code dispatches the existing Celery task; a separate worker must use the same database, Qdrant and OCR environment. A dedicated Render worker is not currently defined.
3. `document_index.parse` uses lightweight text extraction for text PDFs, PyMuPDF page extraction/table support, and existing DOCX/XLSX/CSV/HTML/text and image paths. Empty PDF pages and image files use Tesseract OCR; OCR is not silently skipped. Tesseract and trained-data availability are deployment prerequisites and are absent from the current local Windows host and Render native runtime.
4. Each page is split independently (current 1,000-character chunks with 160 overlap). Stable chunk UUIDs derive from the document UUID plus chunk offset. Page number, source name, nearest PDF outline section, ownership and model/vector version travel with each chunk.
5. Dense and sparse vectors are generated in configurable bounded batches. Qdrant receives named `dense` and `sparse` vectors. Sparse representation uses the project's hashed BM25-compatible tokens with Qdrant IDF; local low-memory deployment retains batch size 1.
6. Qdrant and local passage rows are written in batches. A failed/retried index first clears old points/passages; failures attempt partial-vector cleanup and leave a sanitized failed state.
7. A failed upload retains its original privately in the database for `DOCUMENT_RETRY_RETENTION_DAYS` (default seven days, bounded 1–90). Expiry is applied lazily when the conversation's document list is read or retry is requested. A missing original gets an owner-scoped re-upload path that updates its existing ID. Ready originals remain available for private PDF previews until deletion.

Parsing details and OCR limitations: [OCR_AND_RETRY.md](OCR_AND_RETRY.md).

## Complete query execution workflow

1. `POST /api/threads/{thread_id}/messages` checks session, thread ownership, request limits and supported model. `Accept: application/x-ndjson` selects streaming; otherwise the same graph returns a JSON response.
2. `classify_intent` selects an adaptive route using structured output and server-owned allowed documents. General questions skip document retrieval. Document questions without ready authorized documents abstain. Clarification and resume paths are handled separately.
3. For document/resume queries, `rewrite_query` only calls the model for an actual follow-up or retrieval retry. It uses prior turns without answering and avoids duplicate searches. Retrieval applies the selected document IDs within the already authenticated thread/user boundary.
4. Document search runs dense and sparse Qdrant branches, then Reciprocal Rank Fusion deduplicates and combines rank positions. The local cross-encoder can reorder candidates; Render currently sets `RETRIEVAL_RERANKER=none` for resource safety. Reranking errors retain RRF order.
5. `grade_context` checks whether evidence is sufficient. Insufficient evidence can trigger bounded rewrite/retrieval retries, then abstention. Tool routes validate structured arguments and invoke only their allowed tool.
6. `generate_answer` receives the user question and exact authorized evidence/tool results. `verify_grounding` validates structured citation IDs against retrieved evidence and checks grounding. Invalid drafts can cause a bounded repair/fresh-evidence attempt; when no supported response remains, the graph abstains.
7. Finalization saves the answer in the per-thread checkpointer and saves answer snapshots with exact contexts/metadata for citations and evaluation. HTTP NDJSON emits factual node/activity events and a final answer object; it does not stream private reasoning. A disconnected stream stops accepting events and signals graph cancellation at the next progress callback; an in-flight provider request may finish first.

## Evaluation and observability architecture

- Each generated answer snapshot stores question, final answer, exact retrieval contexts and source metadata. RAGAS evaluates that snapshot rather than re-running retrieval. Metrics are faithfulness, answer relevancy, context precision, context recall and answer correctness. Reference-dependent metrics report unavailable if no trusted reference is supplied.
- Evaluation runs are created pending, execute asynchronously using FastAPI background processing, and persist status/results in the separate evaluation SQLite store. This is not a durable evaluation-job queue.
- `evaluation.benchmark` builds an isolated temporary workspace and local Qdrant corpus from the versioned 61-case synthetic dataset. It emits JSON and CSV and can compare A/B/C retrieval plus optional D generation and RAGAS. Provider modes can incur calls/costs. Regression thresholds are provisional and based on repeated baseline observations.
- LangSmith is opt-in; custom callbacks export allowlisted metadata and suppress prompt/document/answer content. Local observability tests pass. Hosted LangSmith verification remains unconfirmed: previous Render exports returned HTTP 403. A local `generation_trace_id` is not proof of a hosted run.
- HTTP logs use request correlation UUIDs and omit request body/headers. Token/cost values are null when provider metadata/pricing is not reliably available.

## Database and vector metadata design

| Store | Records and role | Current caveat |
| --- | --- | --- |
| Workspace SQLite | Development users, hashed session digests, threads, document metadata/original bytes, local full-text passage index and usage. | Local restart tests pass; not production storage. |
| Managed PostgreSQL | Production workspace tables and conversation/thread ownership; LangGraph uses `PostgresSaver` and a bounded connection pool. | Disposable PostgreSQL integration test is skipped in the default run. PostgreSQL restart recovery is not independently verified here. |
| Qdrant | Chunk points with named dense/sparse vectors and owner/thread/document/page/source/model/version payload. | Live retrieval/access and deployment are distinct from local embedded Qdrant tests. |
| Evaluation SQLite | Answer snapshots, evaluation runs/results and local trace-link mapping. | Separate durability/configuration; production persistence across restarts needs hosting validation. |
| Redis (optional) | Retrieval cache and Celery broker when explicitly configured. | Live Redis failure/recovery and worker restart behavior remain unverified. |

Qdrant point payload fields include `user_id`, `thread_id`, `document_id`, `chunk_id`, `page`/`page_number`, `body`, `filename`/`source_filename`, `section`, `vector_version` and `embedding_model`. Database ownership is checked before retrieval; Qdrant filters also include owner, thread and selected document IDs. A vector result alone never grants authorization.

## Technology selection and trade-offs

- **FastAPI + Python:** async-capable API, straightforward typed validation and Python AI/RAG ecosystem. Synchronous model/index work is mostly dispatched as background/thread work; live process saturation/restart behavior still needs infrastructure checks.
- **LangGraph + typed Pydantic decisions:** explicit inspectable graph/state, conditional paths, checkpointed threads and bounded self-correction. It adds orchestration/model calls and latency; it is not automatically better than a simple RAG path for every question.
- **Groq:** supported chat/structured output and token metadata when returned. Provider availability, model quota and structured-output failures remain external dependencies.
- **Qdrant:** named dense/sparse vectors, filters and efficient vector search. Optional server inference conserves app RAM, while local dense-only benchmark timings do not predict Qdrant Cloud latency.
- **Hashed sparse encoder + RRF:** avoids another large learned sparse model and merges heterogeneous ranks without score calibration. Collision behavior and quality are corpus-dependent; BM25-compatible does not mean a full learned BM25 model.
- **Cross-encoder:** query/candidate pair scoring can improve top rank but costs CPU/memory/latency; the measured synthetic run adds about 166 ms mean retrieval time for C over B.
- **PostgreSQL/SQLite:** PostgreSQL is the intended production source of conversation/document ownership and LangGraph checkpoints; SQLite keeps local development simple. The existing schema migration is a baseline version, not a comprehensive deployment migration pipeline.
- **RAGAS/LangSmith:** evaluation and tracing are optional, measurable add-ons; LLM judge results require human calibration, and external trace export is best effort.
- **React/Vite:** compact SPA and deployment to Vercel. Vitest/RTL tests key flows, but there is no Playwright-level E2E suite.

## Manual Render and Vercel deployment

1. Provision/use the existing Render native Python API service defined in `render.yaml`; do not use automated deployment infrastructure. Set `GROQ_API_KEY`, `DATABASE_URL` (TLS-enabled managed PostgreSQL), `QDRANT_URL`, `QDRANT_API_KEY`, and exact HTTPS `FRONTEND_ORIGINS`. Set `TAVILY_API_KEY` only if web tools are expected. Keep API credentials in Render settings.
2. Use the Blueprint build command `pip install uv && uv sync --frozen`; start command `uv run uvicorn api:app --host 0.0.0.0 --port $PORT --no-access-log`. Keep the health check at `/api/health`; readiness clients may poll `/api/ready`.
3. Confirm the configured Qdrant collection, vector dimensions/model and ownership payload match the deployment. Preserve backups/rollback copies before a vector model/index migration. `DATABASE_URL` enables PostgreSQL workspace storage and the PostgreSQL LangGraph saver.
4. In Vercel configure the existing `frontend` project root, install from `package-lock.json`, build with `npm run build`, output `dist`, and set `VITE_API_URL` to the deployed API origin. No provider keys belong in Vercel.
5. Deploy manually from the hosting dashboards/connected Git branch. Verify health/readiness, login/session, two-user isolation, document upload/index/retry, citations/private PDF preview, streamed chat and evaluation. Current Render native runtime lacks Tesseract: do not claim hosted OCR until an approved runtime supplies the binary and trained data. `REDIS_URL` alone does not provision a Celery worker.

## Known limitations and future improvements

The 61-case dataset is synthetic and not independently reviewed. Full 61-case Agentic/RAGAS comparison, broad human evaluation and LLM-judge reliability are outstanding. Cross-document and adversarial coverage in the dataset is small. Current local one-case agentic observations are diagnostics only.

Render-native OCR is unavailable without Tesseract system runtime; a no-Docker supported provisioning path is not configured. PostgreSQL restart durability, Redis outage/recovery, Celery worker restart, NDJSON disconnect cancellation, hosted LangSmith export and real-browser release journeys need isolated infrastructure/manual checks. Full production readiness is not established. Further improvements include a representative human-reviewed benchmark set, controlled full A/B/C/D generated-answer evaluation, browser E2E coverage, a durable worker deployment only when provisioned, and verified OCR-capable runtime support.

## Final evidence summary

- Full backend: 144 passed, 1 skipped (disposable PostgreSQL), 0 failed; see [TESTING.md](TESTING.md).
- Frontend: 10 mocked Vitest/React Testing Library component tests and 3 Node tests passed; Vite production build passed.
- Full local 61-case A/B/C retrieval benchmark: actual results and command are in [BENCHMARK.md](../evaluation/BENCHMARK.md). No full four-arm quality claim.
- A real-provider local PDF acceptance run uploaded a normal two-page PDF to Qdrant, retrieved two selected-document chunks, validated grounding and citations, and confirmed history/snapshot retention. One real RAGAS evaluation completed on that saved answer: Faithfulness 1.0, Answer Relevancy 0.990586, Context Precision 0.9999999999, Context Recall 1.0, Answer Correctness 0.641282. It is a single-answer diagnostic, not a benchmark or an accuracy-improvement claim.
- After pushing `dec225a`, HTTP checks observed Vercel home HTTP 200 and Render `/api/health` HTTP 200, but Render `/api/ready` returned HTTP 404. Hosted guest session/thread creation and PDF upload succeeded; the two-page PDF reached ready with two chunks. Hosted chat returned HTTP 200 but used web search, cited five unrelated web pages, and omitted current route/retrieval-count fields. Evaluation creation returned HTTP 202 but no completed result was verified before polling timed out. The test thread was deleted. GitHub exposed no deployment record/check run for the commit. The hosted backend is therefore not verified to contain the pushed retrieval/readiness implementation. A Windows browser helper could not start, so no real-browser visual verification is claimed.
- OCR on hosted Render, full four-arm RAGAS benchmarking, hosted LangSmith export, infrastructure recovery and comprehensive browser E2E remain unverified or deferred as listed above.
