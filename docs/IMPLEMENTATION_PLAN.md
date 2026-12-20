# ContextIQ repository audit and implementation plan

Audit date: 2026-12-16. Scope: the local working tree of [RAG-Chatbot-Using-LangGraph](https://github.com/vchbtu71/RAG-Chatbot-Using-LangGraph), including existing staged or unstaged work and untracked files. The local baseline is `main` at `e9f92c4`. The working tree contains upgrade code and deployment artifacts absent from that commit. The public GitHub page was inspected to confirm the repository identity. The revision deployed to Render or Vercel is unknown.

Phase 2 implementation supplement: 2026-12-17. The retrieval sections below reflect the versioned named-vector pipeline now present in the working tree. Hosted Qdrant Cloud and Render behavior still require staging verification.

**Decision.** Continue from the local implementation. Preserve React styling, FastAPI routes, LangGraph, Groq, Qdrant Cloud compatibility and the RAGAS workflow. Target native Render Python and Vercel Vite deployment with manual verification. No container or CI/CD deployment path is included.

## Repository map and verified versions

| Area | Files inspected |
| --- | --- |
| Python entry points and storage | `api.py`, `workspace.py`, `langgraph_rag_backend.py`, `assistant_tools.py`, `document_index.py`, `jobs.py`, `migrate_legacy.py`, `main.py`, `test_qdrant_connection.py`. The native entry point is `api:app`. |
| Evaluation | `evaluation/{routes,schemas,capture,persistence,evaluation_service,evaluation_metrics,ragas_evaluator,benchmark}.py`, the corpus and result JSON, and both evaluation guides. |
| Frontend | `frontend/src/{main.jsx,App.jsx,client.js,WorkspaceTools.jsx,style.css,workspace.css}`, `frontend/src/evaluation/`, `frontend/public/`, `frontend/index.html`, Vite and Vercel settings. |
| Dependencies and configuration | `pyproject.toml`, `uv.lock`, `.python-version`, root and frontend `.env.example`, `frontend/package.json`, `frontend/package-lock.json`, `render.yaml`. |
| Tests and delivery | `tests/test_workspace_api.py`, `tests/test_evaluation_{capture,persistence,routes}.py`, `tests/test_ragas_evaluation.py`, `README.md`. |

Versions below came from the active virtual environment and installed frontend packages. Verify target runtime support again before changing the lockfiles.

Local verification for this audit: all 38 tests passed with `python -B -m unittest discover -s tests -q`. The suite includes mocked failure paths. Hosted providers and the production browser flow were outside this test run.

| Stack | Installed |
| --- | --- |
| Runtime | Python 3.12.13, SQLite 3.53.1, Node 24.11.1 |
| HTTP and orchestration | FastAPI 0.165.0, Uvicorn 0.53.0, LangGraph 1.2.11, LangChain Core 1.9.1, LangChain Groq 1.1.3, Groq SDK 0.37.1 |
| Search and evaluation | qdrant-client 1.20.0, FastEmbed 0.9.1, RAGAS 0.4.4, LangSmith 0.16.9 |
| Auth and services | PyJWT 2.15.1, PostgreSQL checkpointer 3.3.0, psycopg 3.3.10, redis-py 8.2.1, Celery 5.7.0 |
| File parsing and UI | PyMuPDF 2.2, python-docx 1.2.0, openpyxl 3.1.5, BeautifulSoup 4.15.0, React/React DOM 19.3.1, Vite 8.4.0, React Markdown 10.1.0 |

## Current architecture

```mermaid
flowchart LR
  UI["Vercel React and Vite"] -->|"Bearer JWT, multipart, JSON, NDJSON"| API["Render native FastAPI configuration"]
  API --> WS["SQLite ownership, originals, BM25, usage and quotas"]
  API --> G["LangGraph"]
  G --> CP["SQLite checkpoints or optional PostgresSaver"]
  G --> R["Named dense and sparse retrieval, RRF, configurable cross-encoder"]
  R --> Q["Qdrant hybrid v2; legacy dense collection during reindex"]
  R --> WS
  R -.-> RC["Optional Redis retrieval cache"]
  G --> M["Groq"]
  G --> T["Tavily, calculator and Alpha Vantage"]
  API --> J["In-process indexing or Celery when Redis is set"]
  J --> WS
  J --> Q
  API --> E["SQLite snapshots and RAGAS results"]
  E --> M
  G -.-> L["Optional LangSmith tracing"]
```

### API and request flow

- `api.py::lifespan` initializes workspace SQLite. `/api/health` is a liveness response. `/api/resume` serves the intentionally public bundled résumé. `/` serves the frontend build when present. During development Vite proxies `/api` to port 8000. Vercel uses `VITE_API_URL` for the native Render API.
- `POST /api/session` makes a guest workspace. `POST /api/account` upgrades it in place, `POST /api/login` issues an access token and `GET /api/profile` supplies the model list. `workspace.py::principal` decodes HS256 JWTs with issuer and expiry, checks the user record and passes owner identity to the endpoints. `check_owner` and `own_thread` scope the private router. `evaluation_access` scopes evaluation IDs and snapshots to a caller-owned conversation.
- `GET/POST /api/threads` list or create owner-scoped threads. The thread resource reads history via checkpoints and snapshots, or deletes checkpoints, documents and evaluations. `POST .../messages` validates the model and quota, acquires a thread lease in `run_turn`, invokes the graph, saves the final answer and evidence, and writes usage. JSON clients receive the completed turn. NDJSON clients receive activity, optional direct-answer tokens, then a final answer or error. The streaming implementation uses an in-process daemon thread and queue.
- `GET/POST .../documents` list and enqueue documents. `POST .../documents/{doc_id}/retry`, `GET .../documents/{doc_id}/preview` and `DELETE .../documents/{doc_id}` act within the thread. `POST .../pdf` remains the synchronous compatibility route. `POST .../websites` uses Tavily Extract. `PUT .../feedback/{answer_id}` records an answer rating or report. `GET /api/analytics` combines workspace usage and saved metric scores.
- `evaluation/routes.py` starts a run, reads status and results, returns exact snapshots and lists answer or conversation history. A FastAPI background task invokes `evaluation_service.py::evaluate_answer`. `persistence.py::finalize_evaluation` commits the result and terminal status atomically in SQLite. The current graph supplies its final evidence via `run_turn`. `evaluation/capture.py::capture_for_latest_answer` remains a legacy tool-message adapter covered by tests.

### Current LangGraph

```mermaid
flowchart TD
  S([Start]) --> RT["route"]
  RT -->|"documents or public resume"| W["rewrite and increment attempts"]
  RT -->|"chat, web, calculator or stock"| C["converse, optional selected tool, stream output"]
  W --> R["retrieve"]
  R --> G["grade"]
  G -->|"relevant"| A["generate numbered citations"]
  G -->|"insufficient"| N{"Attempt count below two?"}
  A --> V["validate citation indices and grounding"]
  V -->|"pass"| F["finish"]
  V -->|"fail"| N
  N -->|"yes"| W
  N -->|"no"| B["abstain"]
  F --> E([End])
  C --> E
  B --> E
```

`langgraph_rag_backend.py::ChatState` merges `messages` with `add_messages` and carries route, question, query, attempts, evidence, draft and verdict. `build_graph` attaches the conditional edges above. `chatbot` uses the PostgreSQL checkpointer when `DATABASE_URL` is present and SQLite otherwise. `model` lazily caches allowlisted ChatGroq clients with temperature zero, a 60-second timeout and one retry. `GROQ_MODELS` defaults to GPT-OSS 120B and 20B. `converse` binds only the selected tool from `assistant_tools.py` and supplies the current user request to its tool-selection call. Web output has links when generated successfully and follows the direct streaming path. Document grounding runs before cited answers are displayed.

## Feature-gap analysis

Each status describes the local code. Live verification is listed separately where it affects the conclusion.

| Capability | Status | Evidence and gap |
| --- | --- | --- |
| Chat, streaming, model selection and persistence | Implemented | `api.py::send/run_turn/history`, `frontend/src/client.js::streamAnswer`, `App.jsx` and `langgraph_rag_backend.py::model/chatbot`. Streaming cancellation, resumption and hosted model availability are unverified. |
| Authentication and ownership | Partially implemented | `workspace.py::token/principal/check_owner` and `api.py::evaluation_access` protect thread, evaluation and document access. Scrypt protects passwords. The frontend stores a 30-day bearer in browser storage. Server-side revocation, refresh and session expiry recovery are missing. Access is per thread and its documents. Shared document ACLs are outside the current product scope. |
| Legacy data continuity | Partially implemented | `migrate_legacy.py::main` assigns explicitly selected pre-auth chats to an owner. HEAD uses SQLite checkpoints, direct legacy PDF upload and Qdrant cloud inference with MiniLM. The working tree uses a new BGE collection and local embeddings. Old uploads need reindexing and originals may be unavailable. Full restoration and rollback remain unverified. |
| Ingestion, chunking and vector search | Implemented | `document_index.py::parse/index_document/vectors/ensure_collection` splits at 1,000 characters with 160 overlap, batches 64 BGE-small embeddings and writes a named 384-dimensional `dense` vector plus a named BM25-compatible `sparse` vector. Payloads include user, thread, document, chunk, page and source filename. Both query branches apply owner, thread and ready-document filters. Existing vector-version-1 documents remain searchable and have an owner-scoped reindex action. Cloud validation is pending. |
| Hybrid retrieval, rewriting and reranking | Implemented | `document_index.py::search` queries named Qdrant dense and sparse vectors, fuses rankings with RRF, deduplicates chunks, then optionally applies a configurable cross-encoder; failures retain RRF order. A deterministic hashed-token sparse encoder is the no-download default; FastEmbed `Qdrant/bm25` is optional. `langgraph_rag_backend.py::rewrite` skips clear standalone questions and uses validated structured output for contextual follow-ups. Threshold stays unset until corpus/model calibration. |
| Relevance, grounding and bounded retries | Partially implemented | `route/rewrite/grade/validate/next_step` support document relevance and grounding with one retry and abstention. Web and direct branches use `converse`, which has no equivalent structured source validation. Plain-text judge decisions and top-five coverage can fail on multi-document comparisons. |
| Citations, preview and comparison | Implemented | `generate` supplies numbered passages. `api.py::preview` renders a protected PDF page. `App.jsx::citePassages` and `WorkspaceTools.jsx::Sources` link excerpts and previews. The synthetic two-PDF comparison was verified. Sheet, section and website provenance are still coarse. |
| File formats and OCR | Partially implemented | PyMuPDF with table extraction, python-docx, csv, openpyxl, BeautifulSoup for uploaded HTML and Tavily for URL imports. Image OCR and scan fallback call Tesseract. Native OCR runtime, mixed text/image pages and broad parser corpus coverage are unverified. General visual chart interpretation is missing. |
| Prompt-injection boundaries | Partially implemented | `STYLE` labels evidence as untrusted, tools are route-scoped, and the Markdown renderer excludes images. Typed tool policy, structured claims and regression fixtures for injected search and upload content are missing. Prompt rules alone are a probabilistic control. |
| RAGAS per-answer evaluation | Implemented | `evaluation_metrics.py::create_ragas_metric`, `ragas_evaluator.py::build_evaluator_models`, snapshots, persistence and `EvaluationPanel.jsx`. Metrics cover faithfulness, relevancy, context precision and recall, and correctness. Reference-dependent scores can be unavailable. Background runs lack durable restart recovery. |
| Comparable evaluation dataset and retrieval run | Implemented | The 2026-12-17 local run paired all 50 questions across three arms. Dense-only: 100% document Hit@1, 100% expected passages in top five, 14.9 ms mean. Hybrid RRF: 98%, 100%, 15.3 ms. Hybrid plus cached BGE reranker-base: 100%, 100%, 862.5 ms mean including a 4.36 s cold first inference. This is a small synthetic local corpus; MiniLM deployment latency and hosted results remain unverified. See `evaluation/BENCHMARK.md` and `evaluation/retrieval_results.json`. |
| Full answer-quality comparison | Partially implemented | `evaluation/benchmark.py::score_answer` compares two retrieval choices with a shared single generation call. It bypasses the adaptive graph. Only one question has published live RAGAS results, with faithfulness 0.00 for both arms. A 50-question end-to-end comparison with all graph token usage, latency and estimated cost is missing. See `evaluation/BENCHMARK.md`. |
| Activity, analytics and feedback | Implemented | `progress`, `streamAnswer`, `api.py::analytics/feedback` and `WorkspaceTools.jsx` show activity, usage, latency, judgment averages and feedback. Retrieval quality lives in the offline report. A historical Basic vs Advanced dashboard and error-rate view are missing. |
| Observability | Partially implemented | `api.py::run_turn` records token usage, elapsed time and rate-configured cost estimates. `send` and `index_document` log failure classes. LangSmith configuration exists in `.env.example`. Correlated trace verification, per-node or tool timing coverage, token cost attribution and failure visibility are unverified on the hosted stack. |
| PostgreSQL, caching, rate limits and work queue | Partially implemented | `chatbot` has PostgresSaver. `search` uses optional Redis caching. `workspace.py::limit` is SQLite-backed. `dispatch_index` and `jobs.py::run_index` offer Celery via Redis, or FastAPI background tasks. The worker reads local document blobs and metadata, so independently deployed native workers need shared durable state. Route data, lexical index and evaluations still use SQLite. |
| Deployment | Partially implemented | `render.yaml` defines a free native Python service and `frontend/vercel.json` builds Vite. The ephemeral Render filesystem cannot be relied on for SQLite, uploaded originals or model cache across restarts. Current deployed revision, quotas, persistent service entitlements and live health are unverified. [Render disks](https://render.com/docs/disks) |
| Tests and release checks | Partially implemented | Python unit tests and the frontend production build are run manually. Frontend behavior tests and native staging smoke remain missing or unverified. |
| Architecture and operations documentation | Partially implemented | `README.md` and `evaluation/README.md` describe development and migration. A native-only operational runbook needs configuration, recovery, deployment and rollback instructions. |

## Proposed native architecture

```mermaid
flowchart LR
  UI["Vercel React with current design"] -->|"JWT, REST and NDJSON"| API["Render native Python FastAPI"]
  API --> DB["PostgreSQL durable workspace, originals, jobs and evaluations"]
  API --> G["LangGraph with PostgreSQL checkpoints"]
  API --> S["Per-answer RAGAS and benchmark reports"]
  S --> DB
  API --> W["Bounded job executor with PostgreSQL claims"]
  W --> DB
  W --> R["Parsing, BGE embeddings and lexical indexing"]
  R --> Q["Qdrant Cloud dense index"]
  R --> F["Lexical index rebuilt from durable passages"]
  G --> H["Hybrid retrieval and reranking"]
  H --> Q
  H --> F
  H -.-> RC["Optional Redis cache"]
  G --> T["Approved tools and Groq"]
  G -.-> L["Redacted LangSmith traces"]
  API -.-> L
```

Use the existing SQLite FTS5 BM25 path for local development. For native single-instance deployment, rebuild a local lexical index from versioned durable passages before readiness. Benchmark a shared lexical implementation before deploying multiple replicas. Keep PostgreSQL as the durable source for bounded originals initially, with quota and retention limits. Use in-process execution backed by durable job claims if no native worker is available. A separately deployed native worker is optional after verifying its service entitlement and shared database access. Keep the cache optional and keep a persistent queue's job state independent of the cache. [Render native FastAPI](https://render.com/docs/deploy-fastapi) · [Render background workers](https://render.com/docs/background-workers) · [Vercel Vite](https://vercel.com/docs/frameworks/frontend/vite)

## Proposed LangGraph

```mermaid
flowchart TD
  S([Start]) --> R["Classify intent within authorized scope"]
  R -->|"documents or resume"| W["Rewrite and search authorized evidence"]
  R -->|"web or tools"| T["Call selected allowlisted tool with validated arguments"]
  R -->|"direct chat"| C["Generate conversational response"]
  W --> E["Normalize evidence and check coverage"]
  T --> E
  E -->|"sufficient"| G["Generate answer with typed source references"]
  E -->|"insufficient"| B{"Retry remains and deadline allows?"}
  G --> V["Validate claim coverage and references"]
  V -->|"pass"| F["Persist validated answer and evidence"]
  V -->|"fail"| B
  B -->|"yes"| A["Adjust query or regenerate from the same evidence"]
  A -->|"retrieval issue"| W
  A -->|"web evidence issue"| T
  A -->|"generation issue"| G
  B -->|"no"| N["Abstain with a specific reason"]
  C --> F
  F --> Z([End])
  N --> Z
```

Keep upload content out of tool arguments and choose routes from policy-authorized inputs. Start with two attempts and a turn deadline. Keep direct non-document conversation streaming. Emit citation-bearing answers after validation. Preserve provider outages as typed operational failures instead of counting them as missing evidence.

## Phased file-level roadmap

Advance each phase only after demonstrating its acceptance criteria. Establish baseline tests first and land regression tests alongside each later change. Start evaluation harness work early so retrieval and graph changes can be measured on the same corpus.

| Phase | Files and incremental work | Dependencies and risks | Acceptance criteria |
| --- | --- | --- | --- |
| **1. Authentication and user isolation** | Implemented for temporary personal workspaces. `workspace.py`, `api.py`, `frontend/src/client.js`, `WorkspaceTools.jsx`, `migrate_legacy.py`. Each tab receives a server-issued session and user-owned records remain isolated. Google OIDC was removed at the user's request; profile UI is the static “Workspace · Personal account” badge. Existing Google-owned records are not deleted, but Google users cannot reauthenticate after their bearer expires. | Temporary workspaces have no account recovery. Existing Google users should export or migrate data before their current 12-hour session expires. Old OAuth tables, if present in a persistent DB, are left untouched; new code does not create or read them. | Unauthenticated and expired sessions fail; separate tabs/profiles receive independent owners; owner checks continue to apply to threads, documents, evaluations and vectors. No Google OAuth routes, credentials, package or sign-in UI remain in the application. |
| **2. Advanced hybrid retrieval and reranking** | Implemented locally in `document_index.py`, `workspace.py`, `api.py`, `frontend/src/WorkspaceTools.jsx` and `evaluation/benchmark.py`. New uploads write version-2 named vectors with an embedding-model identity; model-mismatched and vector-version-1 documents can be owner-scoped reindexed and use lexical fallback during migration. Paired 50-question results are recorded. The live legacy collection's observed payload has no user or document IDs, so the legacy adapter scopes by verified thread ownership, ready DB documents and unique source filenames until reindex. | Qdrant Cloud schema/filtering smoke passed with synthetic disposable points and was cleaned up. Render health passed after credential rotation, but the Phase 2 source has not yet been deployed. Render cold-start/memory and the configured MiniLM reranker still need staging checks. The alternative BGE-base embedder was not measured because weights were not cached and network access was unavailable. A production embedding migration still requires a new collection name and an operational rollout/rollback on staging. | Local tests cover dense/sparse scope, hybrid ranking, deduplication, empty results, legacy/model migration, follow-up rewriting and reranker failure. Before calling hosted retrieval ready, deploy the reviewed changes, upload/query/delete one test document from the app and verify a two-account isolation test. Do not switch the deployed collection/model until migration is rehearsed and the old collection retained for rollback. |
| **3. Adaptive LangGraph** | `langgraph_rag_backend.py`, `assistant_tools.py`, `api.py`, relevant regressions in `tests/`. Add schema-validated route and judge outputs through the installed Groq integration where supported by the selected model. Normalize tool evidence and add branch-specific policies, bounded retries and a deadline. | Depends on retrieval evidence contracts and provider structured-output support. Preserve direct chat and tool routes. Additional judge calls add latency and cost. | Branch tests cover document, web, calculator, stock, direct chat, no evidence, invalid citations and provider failure. A failed judge cannot loop indefinitely or trigger unauthorized tool actions. |
| **4. Citations and document intelligence** | `document_index.py`, `api.py`, `evaluation/schemas.py`, `frontend/src/WorkspaceTools.jsx`. Extend evidence with stable passage ID and page, sheet or URL locators. Add scan, mixed-page and parser fixtures. Keep the PDF upload and preview contracts. Verify native Tesseract or document OCR availability as opt-in. | Depends on durable originals and accurate parser metadata. OCR language packs, compressed inputs and renderer memory are risks. | Two-document comparisons cite evidence from both sources. PDF previews open the right page and remain private. Supported formats have upload fixtures and clear failure messages. Native OCR either passes its sample or is marked unavailable before upload. |
| **5. Evaluation and benchmarking** | `evaluation/{benchmark,ragas_evaluator,evaluation_service,persistence,schemas,routes}.py`, corpus and results. Preserve RAGAS 0.4.4 collections ascore workflow. Add resumable paired runs over the current 50 cases and expand ambiguity and multi-document coverage. Compare dense plus shared generator against hybrid plus shared generator to isolate retrieval. Report native adaptive end-to-end results separately. | Depends on stable datasets, model IDs, judge behavior, rate limits and budget. Investigate the recorded 0.00 faithfulness sample and keep treatment of citations consistent across arms. | At least 50 paired cases have published attempt and completion counts, RAGAS metrics, retrieval metrics, p50/p95 latency, tokens per stage, price-versioned estimates and abstention or error rates. Missing metrics remain missing. Results are authenticated and individual-answer evaluation still works. |
| **6. Observability — implementation complete for current scope** | Existing `ExecutionTrace`, bounded asynchronous export queue, privacy safeguards, generation/evaluation trace linking, structured request IDs and factual frontend activity events are retained. Local observability regression suite: 7/7 passed. | Live hosted LangSmith verification remains pending: previous export attempts returned HTTP 403. A local generation trace ID is correlation metadata, not proof of successful hosted ingestion. | Current implementation scope is complete locally. Do not claim hosted traces until a run is visible in LangSmith. |
| **7. Native production backend** | `workspace.py`, `api.py`, `jobs.py`, `evaluation/persistence.py`, `render.yaml`, `.env.example`, `README.md`. Migrate durable records to PostgreSQL using explicit schema revisions. Add bounded job claims, idempotency, restart recovery, persistence reconciliation, readiness, graceful stream handling and retention. Keep Redis optional for caching. | Native services have separate filesystems. Free-tier persistence, worker availability and model memory must be verified. PostgresSaver covers checkpoints only. Job operations across Qdrant, Postgres and the lexical index need retries and reconciliation. | Redeploy/restart preserves originals, ownership, chats and results. Interrupted indexing and evaluation recover without duplicate records or visible partial indexes. Staging uses native Python, stable secrets, verified CORS and Qdrant Cloud. Backup and restore are rehearsed with synthetic data. |
| **8. Frontend improvements** | `frontend/src/App.jsx`, `client.js`, `WorkspaceTools.jsx`, `evaluation/components/`, existing CSS. Retain layout and themes. Add paired benchmark report view, availability states, retry/cancellation handling and accessible focus and status updates for citations and jobs. | Depends on stable contracts from phases 4–7. Render a missing result distinctly from a measured zero. Avoid leaking private content in cached assets or client bundles. | Desktop and mobile verify the same visual hierarchy. Users can upload, ask, inspect a citation, recover from a failed job, give feedback and view real benchmark results. No cross-account state remains after logout. |
| **9. Automated testing and manual release** | `tests/`, `render.yaml`, `frontend/vercel.json`, deployment runbook. Keep local unittest/Pytest and npm builds, add UI behavior coverage and a fixture-driven native staging smoke. Separate test credentials from deployment secrets. | Local tests must remain deterministic and free of personal data. Provider smoke must be opt-in with test credentials, quotas and no automatic production mutation. | Tests pass from a clean checkout and Vite builds locally. Native staging verifies session, cross-user access, upload, citation preview, streamed response and evaluation. Release has health checks, migration rehearsal and a tested rollback. |

## Open uncertainties and verification boundaries

- The active deployed revisions, provider quotas, hosted Qdrant collection schema and secret configuration were not inspected. Local configuration and the GitHub source do not establish hosted state.
- Render availability of durable PostgreSQL, native Tesseract and sufficient RAM for the BGE reranker needs staging verification. No paid services are assumed. If the available plan cannot meet restart durability and resource gates, document the supported deployment profile before calling it production-ready.
- The legacy corpus must be inventoried before migration. Confirm which files are still available, what re-upload is required, and whether users have records that cannot be safely mapped to an owner.
- Existing benchmark data shows retrieval ranks and a small synthetic live smoke. A 50-case adaptive score, actual provider bill, hosted traces, live deployment and browser behavior remain unverified by this audit.

## Current phase handoff

Phase 6 (LangSmith observability and agent tracing) is closed as implementation-complete for current project scope. The 7/7 local observability tests passed. Hosted LangSmith trace visibility remains pending because prior exports returned HTTP 403.

Phase 7 is now the active workstream: **Multi-document intelligence and advanced document processing**. Existing multi-document retrieval, page-aware citations, PDF preview, OCR/image processing, office-document parsing, and hybrid retrieval remain in place. Work in this phase should target verified gaps in cross-document evidence handling and document extraction coverage without changing the Phase 6 observability architecture. No phase-7 acceptance result is claimed yet.

## Phase 7: Multi-document intelligence and advanced document processing

Current implementation supports multiple owner-scoped documents in a conversation, UUID document and stable chunk IDs, ready-only hybrid retrieval across the conversation, dense/sparse RRF, optional reranking, page-aware source metadata, citations, PDF page preview, individual deletion, and document retry. The document manager is available in the workspace sidebar. PDF extraction uses PyMuPDF with OCR for pages where text extraction returns empty; office, table, image, CSV, HTML and text parsers remain as implemented.

Phase 7 is **closed as implementation-complete for the current project scope**. Existing multi-document retrieval includes all ready documents in a conversation; per-question document selection is outside the accepted current scope. Docling is not installed or used by this repository. Scanned and complex-layout coverage has not been verified with representative fixtures, and extraction does not expose reliable per-stage progress. These are documented limitations/future scope, not delivered capabilities.

Verification for the document-manager integration: frontend tests passed (3/3), Vite production build passed, and focused document/retrieval backend tests passed (35/35). Later, the user requested the sidebar document list be removed; PDF upload and retrieval remain, while the list controls are hidden. These local tests do not establish hosted multi-account isolation or broad scanned-document quality.
