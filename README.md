# ContextIQ

## Final review and interview material

- [Final architecture, workflows, trade-offs, deployment and verification limits](docs/FINAL_ARCHITECTURE.md)
- [AI/GenAI/Agentic AI interview guide and evidence-based resume bullets](docs/INTERVIEW_GUIDE.md)
- [Reproducible evaluation benchmark and actual measurements](evaluation/BENCHMARK.md)

ContextIQ is an adaptive document research assistant. Upload several documents, ask questions across them, and open cited PDF pages beside an answer. The app keeps the original React themes and supports English and Roman Hinglish.

## Run locally

1. Copy `.env.example` to `.env` and set `GROQ_API_KEY`. Set `TAVILY_API_KEY` to enable web search and website imports.
2. Run `uv sync --frozen` from the repository root. Use Python 3.12 and Node.js 20.19 or later.
3. Start the API with `uv run uvicorn api:app --host 127.0.0.1 --port 8000 --no-access-log`.
4. In `frontend`, run `npm ci` and `npm run dev`. Open the URL Vite prints. To serve the compiled UI directly from FastAPI, run `npm run build` and open port 8000.

The first upload downloads the BGE-small dense model. The default deterministic hashed-token sparse encoder needs no model download; set `RETRIEVAL_SPARSE_MODEL=Qdrant/bm25` to opt into Qdrant FastEmbed's BM25 encoder. The first advanced search downloads the configured 80 MB MiniLM cross-encoder. Configure `FASTEMBED_CACHE_PATH` to reuse downloads. Install Tesseract with the configured language data to index images and scanned pages; set `TESSERACT_CMD`, `TESSDATA_PREFIX`, and `TESSERACT_LANG` when it is not available on `PATH`. Render's native runtime currently does not include Tesseract, so hosted OCR requires a runtime that provisions the executable and trained data. This repository does not add Docker.

## Use the workspace

Attach one or more PDF, DOCX, XLSX, CSV, TXT, Markdown, HTML, PNG, JPEG or WebP files. The **Documents** panel tracks queued, indexing, ready and failed states. It also accepts public HTTPS pages via Tavily. When uploads are ready, ask a question or compare documents. Numbered sources include passage text and page previews for uploaded PDFs.

Opening the app automatically creates a private personal workspace for that browser tab. The sidebar shows **Workspace · Personal account**. There is no Google sign-in or login prompt. Each workspace is isolated using a server-issued session; sessions expire after 12 hours. The browser keeps its opaque bearer and active conversation ID in tab-scoped session storage. An expired session starts a new workspace. Chat history, uploads, previews, feedback and evaluations still require an authorized session.

**Evaluate response** opens answer-specific Response analytics for that answer ID: end-to-end generation time, provider-reported tokens, token total, priced cost when configured, and persisted grounding status. Partial or unavailable provider usage stays labeled. Workspace totals remain in the separate Workspace analytics tab. Estimates in USD appear only when `MODEL_PRICES_JSON` provides rates per million tokens. Evaluation uses the original answer and retrieved passages; it does not change response analytics. Supply a reference answer in the evaluation panel for context precision, recall and answer correctness.

`MODEL_PRICES_JSON` maps each model ID to `[input USD per 1M tokens, output USD per 1M tokens]`. Current published Groq rates are GPT-OSS 120B `[0.33,0.71]` and GPT-OSS 20B `[0.17,0.36]`; the checked-in configuration includes both. For Render, set the same JSON string in the API service's Environment settings. Rates can change, so verify them against the [Groq GPT-OSS 120B](https://console.groq.com/docs/model/openai/gpt-oss-120b) and [GPT-OSS 20B](https://console.groq.com/docs/model/openai/gpt-oss-20b) pages before deployment. Cost is an estimate from provider-reported token totals using standard input pricing; cached-input tokens are not separately reported by the current analytics schema.

## Architecture

```mermaid
flowchart TD
    UI[React workspace] --> API[FastAPI and session ownership checks]
    API --> LG[LangGraph routing]
    LG --> RE[Query rewrite and evidence search]
    RE --> Q[Qdrant named dense BGE vector]
    RE --> S[Qdrant named BM25 sparse vector]
    Q --> R[Reciprocal rank fusion]
    S --> R
    R --> X[MiniLM cross-encoder reranking]
    R --> V[Evidence relevance, generation and citation checks]
    V -->|Bounded retrieval retry| RE
    V --> API
    LG --> G[Groq, Tavily and calculator]
    LG --> P[PostgreSQL checkpoints or local SQLite]
    API --> J[Celery document indexing via Redis]
    J --> Q
    J --> F
    API --> E[RAGAS evaluation and usage records]
```

LangGraph routes among document, resume, web, calculator, stock and general chat requests. For document questions it skips rewriting clear standalone queries, uses validated structured output to resolve contextual follow-ups, retrieves from authorized dense and sparse named-vector branches, combines their rankings with reciprocal rank fusion (RRF), then reranks up to 20 candidates to return five passages. It grades evidence, generates an answer and checks citations and grounding. Retrieval and generation each allow up to two configurable retries (three attempts total); the graph abstains when evidence or validation remains insufficient. The browser receives node lifecycle events and activity over NDJSON and streams generated conversational text. Cited answers appear after validation. Text from retrieved data is treated as evidence and cannot supply tool arguments. See [graph nodes, generated Mermaid diagram, and captured sample trace](docs/AGENTIC_GRAPH.md).

Document citations link to the exact retrieved passage, filename, original PDF page and available outline section. The PDF viewer fetches the private original through the authenticated conversation API and opens the cited page in-browser. Answer snapshots retain citations and excerpts across history reloads. See the [citation and PDF preview guide](docs/CITATIONS_AND_PDF_PREVIEW.md) and its [two-page demo PDF](docs/assets/citation-demo.pdf).

Graph retry limits and execution deadline are configured with `AGENT_MAX_RETRIEVAL_RETRIES` (default 2), `AGENT_MAX_GENERATION_RETRIES` (default 2), and `AGENT_EXECUTION_TIMEOUT_SECONDS` (default 120, clamped to 10–300). A new draft after fresh retrieval uses both budgets. Node boundaries check the deadline and network calls to Groq, Tavily and Alpha Vantage use a timeout capped by the remaining turn time. A long synchronous operation can finish after the deadline. Its result is rejected at the next node boundary.

### Retrieval configuration and index versioning

`EMBEDDING_PROVIDER=local` defaults to `BAAI/bge-small-en-v1.5` (384 dimensions). Render uses `EMBEDDING_PROVIDER=qdrant_cloud` with `sentence-transformers/all-minilm-l6-v2` so embedding inference runs in Qdrant Cloud instead of consuming Render worker memory. Cloud inference uses the installed Qdrant client `cloud_inference=True` option and Qdrant `Document` objects for both upsert and query. The Render collection is a separate `contextiq_qdrant_minilm_v3`; existing BGE points in `contextiq_hybrid_v2` remain intact and must be reindexed into the new collection. Keep the prior collection as rollback until each retained document is reindexed and retrieval is checked. Qdrant's free cluster model availability is account/cluster-specific: check the cluster **Inference** tab and enable inference if needed before indexing. If this collection/model is unavailable, indexing will fail explicitly; do not switch the model in place.

`RETRIEVAL_SPARSE_MODEL` defaults to a deterministic hashed-token BM25-compatible encoder; set it to `Qdrant/bm25` to opt into FastEmbed's model. The collection-level Qdrant IDF modifier weights rare terms. Qdrant collections store named `dense` and `sparse` vectors. Search applies the authenticated user, conversation and ready-document filter independently to both query branches. RRF uses rank positions (`1/(60 + rank)`) and merges duplicate passages before cross-encoder scoring. The default reranker is `Xenova/ms-marco-MiniLM-L-6-v2`; set `RETRIEVAL_RERANKER=none` to skip loading it. A failed local reranker falls back to the fused RRF order.

Configure dense/sparse candidate counts, fused candidates, final context count and RRF constant with `RETRIEVAL_DENSE_TOP_K`, `RETRIEVAL_SPARSE_TOP_K`, `RETRIEVAL_CANDIDATE_K`, `RETRIEVAL_FINAL_K` and `RETRIEVAL_RRF_K`. Initial defaults are 20, 20, 20, 5 and 60. `RETRIEVAL_RELEVANCE_THRESHOLD` is intentionally blank: cross-encoder scores are model-specific, so calibrate it against labeled relevant/irrelevant passages before setting a value. Retrieval evidence includes document/chunk/page identifiers, source name, per-branch ranks and scores, reranker score, stage latency and model/chunking configuration; those exact passages and metadata are persisted in the answer evaluation snapshot.

Existing `rag-chatbot-documents` dense-only points remain available during reindexing (override `CONTEXTIQ_LEGACY_COLLECTION` if your older deployment used a different collection name). The legacy collection observed in staging has only `thread_id`, `filename`, `page`, and `page_content`; retrieval checks the authenticated thread owner against the database, restricts to ready documents and maps only unique filenames. Ambiguous legacy filenames are excluded until reindexing adds document-level metadata. The sidebar marks documents that need migration; press **Reindex** to rebuild them with the configured embedding model in the configured versioned collection. Existing model-mismatched documents use the authorized text-search fallback until rebuilt. Keep the prior collection as a rollback copy until all retained documents show **hybrid index** and retrieval has been checked. New `BAAI/bge-base-en-v1.5` (768 dimensions) experiments run in an isolated benchmark collection. A production embedding-model migration requires a new collection name, verified model-specific capacity and reindexing each retained original; do not change a model in place in a populated collection.

Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY` and `LANGSMITH_PROJECT=contextiq` to trace graph nodes, tool calls, LLM latency and errors. Trace payloads can include conversation and evidence text. Set `LANGSMITH_HIDE_INPUTS=true` and `LANGSMITH_HIDE_OUTPUTS=true` when traces should omit that content. [LangSmith trace setup](https://docs.langchain.com/langsmith/trace-with-langgraph)

## Deploy

Deploy with Render's native Python service from `render.yaml` and the Vite frontend from `frontend` to Vercel. Set `VITE_API_URL` in Vercel. On Render set `DATABASE_URL` to your managed PostgreSQL connection string with TLS enabled and `FRONTEND_ORIGINS` to your exact Vercel origin. `ALLOW_GUEST_SESSIONS=true` creates isolated temporary personal workspaces without an identity provider. Production session, thread ownership, originals and checkpoints use PostgreSQL. New retrieval uses Qdrant named dense and BM25-compatible sparse vectors; PostgreSQL full-text search is used only for legacy-index documents during the versioned migration. Keep `EVALUATION_DB_PATH` on durable storage for evaluation history across redeploys. Native indexing runs in process unless a separately configured worker and Redis are available.

The Render free configuration does not download or load dense embedding weights in the web worker: Qdrant Cloud Inference handles dense vectors, while ingestion still parses and streams one page/chunk at a time and generates sparse terms locally. The free service also disables the local reranker. This avoids the BGE ONNX model's resident memory, the source of repeated 512 MB OOM events. OCR is limited to 3 megapixels. On startup without Redis, queued/indexing jobs left by an interrupted in-process worker are marked failed with a retryable status. Large or complex PDFs can still exceed memory during parsing/OCR; such uploads should be reduced or OCR disabled by using text-based PDFs. The free service uses hybrid fused ranking. Qdrant Cloud inference must be enabled and the configured MiniLM model must appear as available in the cluster's Inference tab. Reindex retained documents after the Render collection changes; the previous BGE collection is preserved for rollback.

### Verify with two accounts

1. Open the app in two independent browser profiles. Each should automatically show **Workspace · Personal account**. In the first, create a chat and upload a PDF. Ask a question, open its cited preview and start an evaluation if the evaluator is configured.
2. In the second profile, confirm the first account's conversation is absent. Use that account's authenticated browser requests to try the first account's thread history, message, document preview, evaluation snapshot and delete URLs. Each must return `404`. A request like `curl -i https://your-api.onrender.com/api/threads` without a session must return `401`.
3. Clear the first tab's site data or open a new private tab. It should receive a new isolated workspace; the old tab's bearer should return `401` after expiration. The automated suite tests expired and revoked sessions.
4. In the original tab, confirm its chat and cited answer remain available after restarting the backend against the same managed database. Confirm evaluation history separately if durable evaluation storage is configured.

### Existing conversations

The Google identity-provider flow has been removed. A Google-authenticated browser session already in use can continue using its current bearer until that session expires (12 hours maximum). After expiry, the app creates a new isolated personal workspace; Google accounts cannot sign in again, and their former records remain stored under the old owner ID. Export or migrate any conversations you need before the current session expires. Moving to PostgreSQL also starts with a new workspace catalog. Preserve backups of the workspace, checkpoints, evaluation store and Qdrant collection before changing the connection string.

- For pre-auth chats in the current checkpointer, run `uv run python migrate_legacy.py --list`. After verifying ownership independently, run `uv run python migrate_legacy.py --owner WORKSPACE_ID THREAD_ID` for a dry run. Repeat with `--apply` to assign only those IDs. Read the destination ID from the target account's authenticated `GET /api/profile`.
- For a previously owned SQLite workspace moving to PostgreSQL, use `uv run python migrate_legacy.py --source-checkpoints BACKUP_CHAT_DB --source-workspace BACKUP_WORKSPACE_DB --source-owner OLD_WORKSPACE_ID --owner NEW_WORKSPACE_ID THREAD_ID`. Verify both identities and thread IDs out of band, then rerun with `--apply`. The owner check uses the backup's actual thread record. The command copies messages and any retained originals. Retry the imported documents from the sidebar to build owner-scoped vectors. Reference the backed-up evaluation database as `EVALUATION_DB_PATH` only on the trusted destination and retain an independent rollback copy.
- For an external backup from before the ownership catalog existed, use `--pre-auth-source` with `--source-checkpoints` only after verifying the conversation's owner independently. External copies require PostgreSQL. The checkpoint, conversation ownership and imported originals commit in one PostgreSQL transaction. Run without `--apply` first. A successful apply prints each thread-to-owner assignment. Save that output with the migration record.
- The tool refuses to overwrite existing checkpoints or transfer ownership. Before a cutover, keep independent workspace, checkpoint and evaluation backups. To roll back a cutover, restore the previous release and reconnect it to the backed-up stores during a maintenance window. Legacy points with only `thread` and `doc` payload fields are excluded from dense search and online deletion. Keep the old collection for rollback or retire its legacy points through a separately verified administrative cleanup. Verify the target owner sees the expected history and a second user sees none of it.

## Verification

```powershell
uv run python -m unittest discover -s tests -v
npm --prefix frontend run build
uv run python -m evaluation.benchmark
```

Set `PHASE1_TEST_DATABASE_URL` to a **disposable test database** to include the PostgreSQL integration case. It uses an isolated temporary schema and exercises authenticated ingestion, retrieval, checkpoint access, deletion, revocation and a simulated failure during legacy import. The LLM and embedding models are mocked in this test. Use the two-profile staging checks to verify real Groq and Qdrant Cloud behavior.

Remove the now-unused `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GOOGLE_REDIRECT_URI` and `AUTH_FRONTEND_URL` variables from the Render service's Environment page. The current code does not read them. Do not delete the Google Cloud OAuth client or database records unless you have separately confirmed they are no longer needed.

The [benchmark report](evaluation/BENCHMARK.md) documents the versioned 61-case suite and measured A/B/C retrieval results. Run `uv run python -m evaluation.benchmark --limit 250 --baseline-repeats 2` to write JSON/CSV results and refresh the Evaluation → Benchmark dashboard. Add `--agentic` to measure the adaptive graph and `--ragas` to generate/judge answers; both make external provider calls and may incur charges. Use `--offset`, `--limit` and `--ragas-arms` for explicit quota-limited batches. The Agentic/RAGAS smoke report has one case with all five metrics; it is not a full comparison. These measurements are local synthetic-corpus results, not hosted Render performance. Human review annotations are pending in `evaluation/datasets/human_review_template.csv`; do not treat model-judge reliability as validated until that representative sample is reviewed. See [evaluation guide](evaluation/README.md) for the RAGAS metrics and exact snapshot workflow.

## Final acceptance evidence (December 21, 2026)

- Backend regression: **144 passed, 1 skipped, 0 failed**; the skipped test requires a disposable PostgreSQL database. Frontend: **13 passed, 0 failed**. The Vite production build passed. Exact commands and warnings are in [docs/TESTING.md](docs/TESTING.md).
- A real local provider smoke used configured Qdrant and Groq services with the two-page `docs/assets/citation-demo.pdf`. Upload reached `ready` with two chunks. Explicit and vague questions with the PDF selected retrieved two chunks, passed grounding, and cited `northstar-annual-report.pdf` on pages 2 and 1. History retained the source contexts and count. General chat without selected documents completed on retry with no document retrieval.
- One real RAGAS evaluation completed on the explicit answer's stored snapshot: Faithfulness 1.0, Answer Relevancy 0.990586, Context Precision 0.9999999999, Context Recall 1.0, and Answer Correctness 0.641282. This is a single-answer diagnostic, not a benchmark or a general quality claim. Full adaptive/four-arm comparison remains future scope.
- Post-push deployment check: Vercel home returned HTTP 200 and Render `/api/health` returned HTTP 200, but Render `/api/ready` still returned HTTP 404. A hosted guest session and isolated thread succeeded; the demo PDF uploaded and reached ready with two chunks. Hosted chat returned HTTP 200 but selected the web route, cited five unrelated web results, and omitted the current route/retrieval-count fields. Hosted evaluation creation returned HTTP 202, but no completed result was verified before polling timed out. The test thread was deleted. The deployed Render backend does not match the pushed local retrieval/readiness implementation; hosted acceptance remains blocked. Windows browser automation could not start its helper, so no real-browser visual verification is claimed.

## Agent observability

See [LangSmith configuration, privacy policy and manual verification](docs/OBSERVABILITY.md). Tracing defaults to off; enabled export contains execution metadata only.

## Deployment and release notes

### Render API

The checked-in `render.yaml` configures a free-tier Python web service. Set `GROQ_API_KEY`, `DATABASE_URL`, `QDRANT_URL`, `QDRANT_API_KEY`, and `FRONTEND_ORIGINS` in the Render dashboard. Use managed PostgreSQL and the Qdrant collection/model settings already provisioned for this deployment. The Render health check uses `/api/health`; `/api/ready` is available for readiness-aware clients. Free instances may sleep and have limited CPU and memory, so first requests and document indexing can be slow. In-process background indexing is not durable across a process restart; Redis/Celery requires a separately managed worker and shared durable document storage before enabling it.

### Vercel frontend

Import the repository's `frontend` directory as the Vercel project root. `frontend/vercel.json` builds with `npm run build` and publishes `dist`. Set `VITE_API_URL` to the deployed Render API origin and set `FRONTEND_ORIGINS` on Render to the exact Vercel origin. Redeploy after changing either value.

### Environment variable requirements

Copy `.env.example` to `.env` for local development and keep it untracked. At minimum, configure `GROQ_API_KEY` for answer generation. Configure `QDRANT_URL` and `QDRANT_API_KEY` for remote vector storage, `DATABASE_URL` for durable PostgreSQL workspace data, and `TAVILY_API_KEY` for web search and page ingestion. Frontend builds use `VITE_API_URL`; never put server credentials in frontend variables. See `.env.example`, `frontend/.env.example`, and `render.yaml` for supported options. Production requires `APP_ENV=production`, `DATABASE_URL`, and HTTPS-only frontend origins. Keep credentials in hosting environment settings, not source control.

## Testing

Local backend/frontend test commands, coverage results, integration-test safety notes and a manual browser checklist are in [docs/TESTING.md](docs/TESTING.md).

## Demo workflow

1. Open the deployed Vercel app; the workspace now appears directly without a full-screen wake-up page. If the backend is unavailable, use the inline workspace error to retry after the service wakes.
2. Upload a small text-based PDF and confirm it moves from queued/indexing to ready.
3. Ask a question answered by the PDF and inspect citations and the source preview.
4. Upload a second document and ask a cross-document comparison question.
5. Ask a general question to exercise non-document routing.
6. Optionally import a public page or an image/scanned PDF where OCR is available; verify ownership and source attribution.
7. Open evaluation controls for a grounded answer if the demo includes evaluation.

## Known limitations

- PDF parsing and indexing latency varies with page count, scan content, provider latency, and free-tier CPU/RAM. The frontend shows indeterminate progress when the backend does not expose measurable stage progress; it does not claim estimated percentages.
- Local embedding batch measurements are not proof of Qdrant Cloud or complete ingestion performance. Keep low-memory batch size 1 on constrained deployment until representative production measurements justify a change.
- Render free-tier cold starts can take a minute or longer. In-process indexing jobs may be interrupted by restarts; durable Celery processing needs a separately provisioned worker and durable shared storage.
- OCR requires a Tesseract executable plus the configured trained data (`TESSERACT_LANG`, default `eng`). OCR checks configured Windows/Linux executable paths and reports missing language data rather than inventing extracted text. Render native instances do not include Tesseract, and an officially supported no-Docker native installation is not configured here; image/scanned-PDF OCR remains unavailable in the current hosted runtime until its environment supplies Tesseract. Docling is not installed in the current dependency set; existing PyMuPDF, office, image, OCR, and table paths remain as implemented.
- See [docs/OCR_AND_RETRY.md](docs/OCR_AND_RETRY.md) for OCR environment variables, retry versus re-upload behavior, and verification limits.
- Live browser end-to-end verification and a current hosted cold-start benchmark are not part of this repository's automated test suite.

## Future scope

Measure representative PDF ingestion on the actual Render/Qdrant deployment, separating transfer, queue, parsing/OCR, dense and sparse embedding, and vector upsert time. Consider durable worker infrastructure only if restart/concurrency measurements require it. Add browser-level regression coverage for readiness, upload processing, queued document questions, citations, and multimodal fixtures. Further PDF ingestion optimization remains future scope; current observed latency is accepted for project completion.

## Development freeze

Core portfolio features are frozen; only critical release defects may be fixed. The latest local source verification has 156 passing backend tests, 1 PostgreSQL-dependent skip, and 23 passing frontend tests; the production build passed. A live local document answer retrieved five contexts and cited the uploaded PDF page. Real single-answer RAGAS checks scored 2/5 metrics without a reference and 3/5 with a trusted reference because provider rate limits left Context Precision and, in the reference run, Answer Correctness unscored. These are diagnostics, not benchmark results. Local Redis and PostgreSQL URLs were not configured, so their live persistence/cache checks and Celery worker recovery remain unverified. Vercel production was Ready on commit `05767bd`, and its public URL returned HTTP 200. Render was manually deployed from that commit; public `/api/health` and `/api/ready` returned HTTP 200, with database and Qdrant ready. A hosted temporary guest session and PDF upload succeeded, and the synthetic one-page PDF reached `ready`; the chat request then returned HTTP 503 because the model provider was busy. The temporary conversation was deleted and the guest session revoked. Hosted retrieval, citations and answer evaluation were not verified in this smoke test.

Deferred scope includes horizontal scaling, comprehensive infrastructure recovery testing, a dedicated hosted Celery worker, durable evaluation jobs, a broader migration lifecycle, historical evaluation analytics, comprehensive Playwright E2E, full adaptive-RAG quality benchmarking, hosted LangSmith verification, hosted OCR provisioning, and further nonessential performance tuning. These are explicitly frozen as future work, not active implementation tasks.
