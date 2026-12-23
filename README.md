# ContextIQ

### An evidence-first Agentic RAG workspace for asking better questions across your documents.

ContextIQ is a full-stack document research assistant built to make the decisions behind a RAG answer inspectable. It routes questions, searches only the documents authorized for the current conversation, preserves page-level evidence, validates citations, and records per-answer analytics. General chat can take a direct path without document retrieval.

> **Release verification (December 21, 2026):** 156 backend tests passed, 1 PostgreSQL integration test was skipped, 23 frontend tests passed, and the Vite production build passed. Render health and readiness returned HTTP 200. The hosted provider returned a Groq rate-limit error during chat, so hosted answer generation is **not currently verified**. Details and limitations are in [Testing and release evidence](docs/TESTING.md).

[Architecture](#architecture) · [How it works](#how-it-works) · [Technology](#technology-and-tools) · [Run locally](#run-locally) · [Verification](#verification) · [Limitations](#known-limitations)

## Why this project is interesting

- **A graph that makes decisions:** LangGraph routes general chat, document questions, resume questions, web search, calculator, stock lookup, and clarification instead of forcing every prompt through retrieval.
- **Retrieval with provenance:** dense and sparse Qdrant searches are fused with Reciprocal Rank Fusion, optionally reranked, and kept attached to document, chunk, and page metadata.
- **Evidence has to survive validation:** citations are checked against the retrieved evidence for that answer. If evidence remains insufficient after bounded attempts, the graph can abstain.
- **Isolation is enforced in the data path:** conversation ownership is checked by the API, and retrieval filters include the authorized user, conversation, and selected ready documents.
- **Evaluation is tied to the generated answer:** RAGAS uses the answer's saved contexts instead of retrieving a different set during evaluation. Evaluation metrics stay separate from response analytics.
- **Operational behavior is visible:** factual graph events can stream to the UI; LangSmith export is optional and designed to omit prompts, document text, answers, credentials, and raw tool output.

This is a portfolio project with measurable trade-offs and explicit limitations, not a claim that every hosted provider path is production-ready.

## Architecture

```mermaid
%%{init: {"theme":"base","themeVariables":{"background":"#050505","primaryColor":"#2f2f2f","primaryTextColor":"#ededed","primaryBorderColor":"#454545","lineColor":"#a5a5a5","secondaryColor":"#080d10","tertiaryColor":"#080d0a","fontFamily":"Inter, ui-sans-serif, system-ui"}}}%%
flowchart TB
    subgraph Client[Browser - React and Vite]
        UI[Chat, documents, citations, analytics]
        EVENTS[NDJSON activity and answer events]
    end

    subgraph API[FastAPI application]
        AUTH[Session, ownership, request limits]
        INGEST[Async upload and indexing orchestration]
        GRAPH[Adaptive LangGraph]
        SNAP[Answer snapshots and response analytics]
        EVAL[RAGAS evaluation API]
    end

    subgraph Ingest[Document ingestion]
        PARSE[PDF, office, text, image extraction]
        OCR[Tesseract OCR when required and available]
        CHUNK[Page-aware chunks and source metadata]
        VECT[Dense and sparse vectors]
    end

    subgraph Retrieval[Evidence retrieval]
        DENSE[Qdrant dense search]
        SPARSE[Qdrant sparse search]
        RRF[Reciprocal Rank Fusion and deduplication]
        RERANK[Optional cross-encoder reranking]
        GRADE[Context grading]
        VALIDATE[Grounding and citation validation]
    end

    STORE[(PostgreSQL in configured deployments<br/>SQLite development fallback)]
    QDRANT[(Qdrant named vectors and payload filters)]
    PROVIDER[Groq chat and structured output]
    TOOLS[Tavily, calculator, Alpha Vantage]
    REDIS[(Optional Redis broker/cache)]
    CELERY[Optional Celery indexing worker]
    LANGSMITH[Optional metadata-only LangSmith export]

    UI -->|Authenticated JSON or NDJSON| AUTH
    AUTH --> GRAPH
    AUTH --> INGEST
    INGEST --> PARSE
        PARSE -->|Text extraction succeeds| CHUNK
        PARSE -->|Scanned page or image requires OCR| OCR --> CHUNK
    CHUNK --> VECT
    VECT --> QDRANT
    INGEST --> STORE
    INGEST -. optional dispatch .-> REDIS --> CELERY --> PARSE
    GRAPH --> DENSE --> RRF
    GRAPH --> SPARSE --> RRF
    RRF --> RERANK --> GRADE --> PROVIDER --> VALIDATE
    GRAPH --> PROVIDER
    GRAPH --> TOOLS
    VALIDATE --> SNAP --> STORE
    GRAPH --> EVENTS --> UI
    SNAP --> EVAL
    GRAPH -. opt-in safe metadata .-> LANGSMITH

    classDef neutral fill:#2f2f2f,stroke:#454545,stroke-width:1px,color:#ededed;
    classDef api fill:#10151a,stroke:#49515a,stroke-width:1px,color:#ededed;
    classDef semantic fill:#080d12,stroke:#34414a,stroke-width:1px,color:#ededed;
    classDef keyword fill:#080e0a,stroke:#34483a,stroke-width:1px,color:#ededed;
    classDef gold fill:#171309,stroke:#675535,stroke-width:1px,color:#f0ece2;
    classDef green fill:#09130e,stroke:#296548,stroke-width:1px,color:#e7f1eb;
    classDef storage fill:#292929,stroke:#494949,stroke-width:1px,color:#ededed;
    classDef optional fill:#171717,stroke:#484848,stroke-width:1px,stroke-dasharray:4 3,color:#c8c8c8;
    class UI,EVENTS neutral;
    class AUTH,INGEST,GRAPH,SNAP,EVAL api;
    class PARSE,CHUNK,VECT neutral;
    class OCR gold;
    class DENSE semantic;
    class SPARSE keyword;
    class RRF neutral;
    class RERANK,GRADE gold;
    class VALIDATE green;
    class STORE,QDRANT storage;
    class PROVIDER,TOOLS api;
    class REDIS,CELERY,LANGSMITH optional;
    style Client fill:#050505,stroke:#303030,stroke-width:1px
    style API fill:#050505,stroke:#303030,stroke-width:1px
    style Ingest fill:#050505,stroke:#303030,stroke-width:1px
    style Retrieval fill:#050505,stroke:#303030,stroke-width:1px
```

### Query graph at a glance

```mermaid
%%{init: {"theme":"base","themeVariables":{"background":"#050505","primaryColor":"#2f2f2f","primaryTextColor":"#ededed","primaryBorderColor":"#454545","lineColor":"#a5a5a5","secondaryColor":"#080d10","tertiaryColor":"#09130e","fontFamily":"Inter, ui-sans-serif, system-ui"}}}%%
flowchart TD
    START([User question and conversation]) --> CLASSIFY[classify_intent]
    CLASSIFY -->|documents or resume| REWRITE[rewrite_query]
    CLASSIFY -->|web| WEB[execute_web_search]
    CLASSIFY -->|calculator| CALC[execute_calculator]
    CLASSIFY -->|stock| STOCK[execute_stock_lookup]
    CLASSIFY -->|general| GENERATE[generate_answer]
    CLASSIFY -->|clarification| CLARIFY[request_clarification]

    REWRITE --> RETRIEVE[hybrid_retrieve]
    RETRIEVE --> RERANK[rerank_documents]
    RERANK --> GRADE[grade_context]
    GRADE -->|Enough evidence| GENERATE
    GRADE -->|Not enough and retrieval budget remains| REWRITE
    GRADE -->|No evidence or retry budget exhausted| ABSTAIN[abstain_response]

    WEB --> GENERATE
    CALC --> GENERATE
    STOCK --> GENERATE
    GENERATE --> VERIFY[verify_grounding]
    VERIFY -->|Valid answer and citations| FINAL[finalize_response]
    VERIFY -->|Fresh evidence requested and budget remains| REWRITE
    VERIFY -->|Answer repair budget remains| GENERATE
    VERIFY -->|Could not verify safely| ABSTAIN
    CLARIFY --> FINAL
    ABSTAIN --> FINAL

    classDef neutral fill:#2f2f2f,stroke:#454545,stroke-width:1px,color:#ededed;
    classDef route fill:#090d11,stroke:#454545,stroke-width:1px,color:#ededed;
    classDef evidence fill:#171309,stroke:#675535,stroke-width:1px,color:#f0ece2;
    classDef tool fill:#08100b,stroke:#34483a,stroke-width:1px,color:#ededed;
    classDef success fill:#09130e,stroke:#296548,stroke-width:1px,color:#e7f1eb;
    classDef fail fill:#17100c,stroke:#6a3d2b,stroke-width:1px,color:#f0e7e2;
    class START,FINAL neutral;
    class CLASSIFY,REWRITE,RETRIEVE,RERANK route;
    class GRADE,VERIFY evidence;
    class WEB,CALC,STOCK,GENERATE tool;
    class CLARIFY success;
    class ABSTAIN fail;
```

`classify_intent` is the entry point for every turn. It chooses one route from server-validated structured output, then applies deterministic safeguards so an explicit authorized document selection cannot be bypassed by a generic route. The diagram shows conditional edges: general chat skips retrieval, and a clear standalone document question can pass through `rewrite_query` without making a rewrite-model call.

### Hybrid retrieval flow

```mermaid
%%{init: {"theme":"base","themeVariables":{"background":"#050505","primaryColor":"#2f2f2f","primaryTextColor":"#ededed","primaryBorderColor":"#454545","lineColor":"#a5a5a5","secondaryColor":"#080d12","tertiaryColor":"#080e0a","fontFamily":"Inter, ui-sans-serif, system-ui"}}}%%
flowchart LR
    Q[Authorized query and selected document IDs] --> D[Dense semantic search]
    Q --> S[Sparse keyword search]
    D -->|ranked chunks and metadata| F[Reciprocal Rank Fusion]
    S -->|ranked chunks and metadata| F
    F -->|deduplicated candidates| X[Optional cross-encoder]
    X --> G[Context relevance grading]
    G -->|accepted evidence| A[Answer generation]
    G -->|insufficient| RW[Rewrite and bounded retrieval retry]
    RW --> D
    RW --> S

    classDef neutral fill:#2f2f2f,stroke:#454545,stroke-width:1px,color:#ededed;
    classDef semantic fill:#080d12,stroke:#34414a,stroke-width:1px,color:#ededed;
    classDef keyword fill:#080e0a,stroke:#34483a,stroke-width:1px,color:#ededed;
    classDef gold fill:#171309,stroke:#675535,stroke-width:1px,color:#f0ece2;
    classDef green fill:#09130e,stroke:#296548,stroke-width:1px,color:#e7f1eb;
    class Q neutral;
    class D semantic;
    class S keyword;
    class F,X,G gold;
    class A green;
    class RW neutral;
```

Dense and sparse branches use the same owner, conversation, ready-document, and user-selection filters. The sparse path uses deterministic hashed BM25-compatible tokens (not a learned sparse model); Qdrant applies IDF weighting. RRF combines ranks instead of comparing scores from different retrievers. Duplicate passages are removed before optional cross-encoder scoring. On the current Render configuration the local cross-encoder is disabled for memory safety, so the fused RRF order is used there.

### What each graph node does

| Node | Role in one sentence |
| --- | --- |
| `classify_intent` | Checks the authenticated conversation's ready documents and selects document, resume, web, calculator, stock, general, or clarification route. |
| `rewrite_query` | Resolves references in conversational follow-ups or produces a materially different query after an insufficient-evidence retry; otherwise keeps the original question. |
| `hybrid_retrieve` | Searches Qdrant dense and sparse vectors with authorized scope, or selects local resume passages for the resume route. |
| `rerank_documents` | Optionally scores fused document candidates with the configured cross-encoder and carries source metadata through unchanged. |
| `grade_context` | Decides whether retrieved passages contain enough information and either continues, retries retrieval within budget, or abstains. |
| `execute_web_search` | Builds and validates a Tavily query, then keeps returned evidence attached to its source URLs. |
| `execute_calculator` | Validates finite operands and an allowed arithmetic operation before computing the result. |
| `execute_stock_lookup` | Validates a stock symbol and checks the provider quote before creating sourced output. |
| `generate_answer` | Produces a direct answer or a source-grounded answer with citation markers, depending on route and evidence. |
| `verify_grounding` | Validates citation indices and evidence support, then routes to finalization, a bounded repair/retrieval path, or abstention. |
| `request_clarification` | Asks one focused question when the request lacks an essential subject. |
| `abstain_response` | Explains that available evidence or a required tool could not support a safe answer. |
| `finalize_response` | Saves the user-visible answer and exact evidence snapshot for history, sources, and evaluation. |

The graph has independent retrieval and generation retry budgets (default two retries each, configurable up to five) and an execution deadline (default 120 seconds). Rate limits and provider errors are surfaced as errors; the graph does not fabricate a successful answer.

## How it works

### 1. Document upload and indexing

1. The browser displays and prechecks separate file limits: PDFs up to 100 MiB and images up to 10 MiB. The API enforces the same configurable limits (`MAX_PDF_SIZE_MB`, `MAX_IMAGE_SIZE_MB`), checks received size and file content, then creates an owner-scoped document record. Asynchronous acceptance returns HTTP 202; exceeding a limit returns HTTP 413.
2. FastAPI background tasks perform the default in-process dispatch. When Redis and a compatible worker are configured, the existing Celery path can dispatch indexing instead.
3. Text PDFs use lightweight extraction. PyMuPDF handles PDF page text and outlines; geometric table reconstruction is opt-in because it can make illustrated PDFs slow to index. Set `PDF_TABLE_EXTRACTION=true` for table-heavy PDFs when improved table layout is needed. Existing readers support DOCX, XLSX, CSV, HTML, Markdown, and text. Images and pages requiring OCR use Tesseract when its executable and language data are installed.
4. Pages are chunked independently. Each passage keeps stable document/chunk identifiers, original page, filename, and available section metadata.
5. Dense and sparse vectors are written as named Qdrant vectors. Low-memory mode retains conservative batch size 1. Failed indexing attempts clean up partial vector writes where possible.
6. The document list exposes queued, indexing, ready, and failed states. Original PDFs and cited excerpts are fetched through authenticated conversation-scoped endpoints; no public file URL is issued.

The 100 MiB PDF limit is an upload-acceptance ceiling, not a guarantee that a hosted instance can finish indexing every file of that size. Original files use the existing database BLOB storage; parsing also needs memory and CPU after upload. The checked-in Render service uses the free plan, currently documented by Render as 512 MB RAM and 0.1 CPU. A 100 MiB upload can require more memory during multipart handling, BLOB persistence and parsing, so hosted processing at 50 MiB and near 100 MiB has not been verified by this change. Review the [current Render compute limits](https://render.com/docs/compute-plans) before setting production expectations.

### 2. Question to grounded answer

1. FastAPI authenticates the session, checks conversation ownership, validates the model and request, and accepts normal JSON or NDJSON streaming.
2. The composer sends the exact selected/attached document IDs. If a request arrives before indexing is ready, the backend returns a structured retriable response without invoking the graph. The browser keeps the query queued and sends it once those exact files are ready. The graph cannot route an explicit nonempty document selection to general or web answering; an intentionally empty selection preserves adaptive general/web routing.
3. The graph rewrites a query only when conversation context or a retrieval retry requires it. Dense and sparse retrieval run with matching authorization filters.
4. RRF combines and deduplicates ranks. A configured cross-encoder may reorder candidates; if reranking is disabled or fails, fused ranking remains available.
5. Context grading decides whether evidence is sufficient. Retrieval and answer repair each have bounded retry budgets and a graph execution deadline.
6. The answer uses numbered evidence. Citation references are validated against the actual evidence list, and grounding checks can trigger a repair or abstention.
7. The app persists the answer and its exact evidence snapshot, citation metadata, generation trace link, and answer-specific latency/usage data. History reloads those saved sources.

### 3. Evaluation and observability

- The RAGAS dashboard scores saved answer snapshots and displays unavailable or failed metrics explicitly. It does not silently substitute a new retrieval result.
- Response Analytics are keyed to an answer and are kept separate from workspace totals and later evaluation runs.
- The versioned 61-case synthetic dataset supports repeatable A/B/C retrieval comparison and optional adaptive/RAGAS runs. A full four-arm generated-answer comparison and independent human review are still future scope.
- LangSmith export is opt-in. Local observability tests pass, but prior hosted exports received HTTP 403; hosted trace ingestion is unverified.
- The agent activity UI shows factual node status and tool outcomes only, not private chain-of-thought.

## Technology and tools

| Area | Implemented tools | Why they are used |
| --- | --- | --- |
| Frontend | React 19, Vite, React Markdown, `remark-gfm`, Lucide | Responsive chat workspace, markdown answers, tables, sources, document controls, evaluation panels, and themes. |
| API | Python 3.12, FastAPI, Pydantic, Uvicorn | Typed request validation, authenticated endpoints, readiness, document APIs, and NDJSON streaming. |
| Agent orchestration | LangGraph, LangChain | Explicit route/state graph, conversation checkpointing, bounded retries, tool routing, and factual node events. |
| Chat model | Groq through `ChatGroq`; configured model `openai/gpt-oss-120b` | Answer generation and structured decisions when the provider is available. The current hosted provider can rate-limit requests. |
| Vector retrieval | Qdrant, FastEmbed, dense vectors, sparse vectors, RRF, optional MiniLM cross-encoder | Metadata-filtered hybrid search, rank fusion, deduplication, and optional candidate reranking. |
| Document processing | PyMuPDF, python-docx, openpyxl, BeautifulSoup, Tesseract (system executable) | Page-aware PDF and office/text extraction, tables, and conditional OCR. Tesseract is not provisioned in the current Render native runtime. |
| External tools | Tavily, calculator, Alpha Vantage | Optional web search, deterministic arithmetic, and stock quote lookup. External keys are needed for hosted web/stock calls. |
| Persistence | PostgreSQL + LangGraph `PostgresSaver` when configured; SQLite development fallback; Qdrant for vectors | Workspace/checkpoint persistence, local development, and document evidence search. PostgreSQL restart recovery has not been independently verified in this release check. |
| Optional jobs/cache | Celery and Redis | Existing optional indexing dispatch and retrieval cache. A dedicated hosted worker and live recovery checks are not configured/verified. |
| Evaluation | RAGAS, versioned JSONL cases, JSON/CSV reports | Per-answer metrics and repeatable retrieval benchmarking, with failures and unavailable metrics retained. |
| Observability | LangSmith, custom `ExecutionTrace`, structured logs, request IDs | Opt-in trace correlation and factual execution telemetry with content redaction. Hosted LangSmith acceptance remains unverified. |
| Tests | Pytest, pytest-cov, Vitest, React Testing Library, Node test runner | Deterministic backend/API and frontend behavior tests. No Playwright E2E suite is configured. |
| Source and hosting | Git, GitHub, Render, Vercel | GitHub stores the project; the Python API and React frontend use their existing native hosting services. Releases are deployed manually. |

## Local setup

### Requirements

- Python 3.12
- Node.js 20.19 or later
- Qdrant local embedded mode or an accessible Qdrant endpoint
- A Groq API key for real answer generation
- Tesseract plus language data only for OCR paths

### Start the app

```powershell
Copy-Item .env.example .env
# Add GROQ_API_KEY to .env. Add Qdrant/Tavily/Alpha Vantage values only if using those services.
uv sync --frozen
uv run uvicorn api:app --host 127.0.0.1 --port 8000 --no-access-log
```

In another terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Open the Vite URL printed in the terminal. For a single-process preview, run `npm run build` in `frontend`; FastAPI serves `frontend/dist`.

The first local dense embedding and cross-encoder requests may download model files. Set `FASTEMBED_CACHE_PATH` to keep the cache in a known location. Local default dense model is `BAAI/bge-small-en-v1.5`; the Render configuration uses Qdrant Cloud Inference with a separate MiniLM collection.

### Environment variables

Start from [.env.example](.env.example); never commit `.env` or provider credentials.

| Variable | Purpose |
| --- | --- |
| `MAX_PDF_SIZE_MB`, `MAX_IMAGE_SIZE_MB` | Backend upload caps in whole MiB; defaults are `100` and `10`. |
| `VITE_MAX_PDF_SIZE_MB`, `VITE_MAX_IMAGE_SIZE_MB` | Vercel-side size precheck and upload-limit label; keep these matched to the backend values. |
| `GROQ_API_KEY` | Required for real LLM requests. |
| `QDRANT_URL`, `QDRANT_API_KEY` | Qdrant Cloud connection; leave the URL blank for local embedded Qdrant. |
| `FRONTEND_ORIGINS`, `APP_ENV` | Exact CORS origins and environment validation. |
| `DATABASE_URL` | Optional managed PostgreSQL; SQLite is the development fallback. |
| `TAVILY_API_KEY`, `ALPHA_VANTAGE_API_KEY` | Optional web-search and stock tools. |
| `MODEL_PRICES_JSON` | Optional per-model input/output USD rates per million tokens; cost is unavailable without applicable rates and complete provider usage. |
| `REDIS_URL` | Optional Redis broker/cache; Celery execution also requires a running compatible worker. |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | Optional external trace export; disabled by default. |
| `TESSERACT_CMD`, `TESSDATA_PREFIX`, `TESSERACT_LANG` | OCR executable and language configuration for the environment that runs indexing. |
| `PDF_TABLE_EXTRACTION` | Set to `true` to reconstruct PDF tables geometrically; disabled by default for faster PDF parsing. |
| `AGENT_MAX_RETRIEVAL_RETRIES`, `AGENT_MAX_GENERATION_RETRIES`, `AGENT_EXECUTION_TIMEOUT_SECONDS` | Bounded graph retry and turn deadline controls. |

See [production backend notes](docs/PRODUCTION_BACKEND.md), [OCR and retry behavior](docs/OCR_AND_RETRY.md), and [observability configuration](docs/OBSERVABILITY.md) for operational detail.

## Verification

### Current local regression results

| Check | Result |
| --- | --- |
| Backend: `uv run python -m pytest -q -rs` | **161 passed, 1 skipped, 0 failed**; the skipped test needs a disposable PostgreSQL service. |
| Frontend: `npm.cmd test` | **24 passed, 0 failed** (21 Vitest/RTL component tests and 3 Node tests). |
| Frontend production build: `npm.cmd run build` | **Passed**. |
| Hosted Render health/readiness | Both HTTP 200; readiness reported database and Qdrant ready. |
| Hosted synthetic PDF ingestion | Upload accepted and document reached `ready`. |
| Hosted chat | **Blocked**: Groq returned a rate-limit exception (provider HTTP 429, surfaced by the app as HTTP 503). No answer was generated in that hosted smoke. |

The latest hosted status and exact RAGAS diagnostics are recorded in [docs/TESTING.md](docs/TESTING.md). Backend and frontend tests use mocks for paid/provider behavior where applicable; passing tests do not prove hosted model availability.

### Reproduce the local retrieval benchmark

```powershell
uv run python -m evaluation.benchmark --limit 61 --baseline-repeats 2 --output .data/retrieval-review.json
```

On the recorded 61-case synthetic corpus, a local run measured:

| Configuration | Hit@1 | Recall@5 | MRR@5 | Mean retrieval |
| --- | ---: | ---: | ---: | ---: |
| Dense baseline | 98.3% | 100.0% | 0.9914 | 21.0 ms |
| Hybrid + RRF | 96.6% | 98.3% | 0.9741 | 21.0 ms |
| Hybrid + reranking | 98.3% | 100.0% | 0.9914 | 186.9 ms |

These are local retrieval-only results from synthetic data, not hosted latency or generated-answer quality. Reranking added about 165.9 ms mean retrieval time over hybrid RRF in that run. See the full [benchmark methodology and report](evaluation/BENCHMARK.md).

## Deployment

- **API:** existing native Python web service in [render.yaml](render.yaml), deployed on Render. Build: `pip install uv && uv sync --frozen`; start: `uv run uvicorn api:app --host 0.0.0.0 --port $PORT --no-access-log`.
- **Frontend:** existing Vite project deployed on Vercel from `frontend`; set `VITE_API_URL` to the Render API origin and set `VITE_MAX_PDF_SIZE_MB` / `VITE_MAX_IMAGE_SIZE_MB` to match the backend caps.
- **Secrets:** set `GROQ_API_KEY`, Qdrant credentials, database URL, CORS origin, and optional tool keys in the relevant hosting environment settings. Never place backend keys in Vercel/frontend variables or Git.
- **Health:** Render checks `/api/health`; clients can use `/api/ready` for required dependency readiness.
- **No Docker or CI/CD:** deployment remains through the existing native hosting services and their dashboards.

See [manual deployment and infrastructure notes](docs/FINAL_ARCHITECTURE.md#manual-render-and-vercel-deployment) for data stores, migration and rollback constraints.

## Known limitations

- Groq hosted chat was rate-limited during the latest hosted answer attempt. The app correctly returned a provider error instead of inventing an answer. Provider quota category and `Retry-After` detail were not available to this verification.
- Render health and readiness are verified; hosted PDF ingestion reached `ready`; the latest hosted retrieval/citation/answer path did not complete due to the provider response.
- Render's native environment does not currently provision Tesseract. Hosted image/scanned-PDF OCR needs an OCR-capable runtime. Docling is not in the active dependency set.
- PostgreSQL restart persistence, live Redis cache recovery, Celery worker restart recovery, hosted LangSmith ingestion, and full browser E2E remain unverified.
- The evaluation suite has 61 synthetic cases. Full controlled A/B/C/D generated-answer benchmarking, a 100-case independently reviewed dataset, independent human scoring, and judge-reliability validation remain future work.
- Current RAGAS hosted/provider attempts were rate-limited. Single-answer RAGAS numbers are diagnostics only and must not be presented as aggregate benchmark scores.

## Project walkthrough

1. Start at [the final architecture](docs/FINAL_ARCHITECTURE.md) to see the system boundaries and storage trade-offs.
2. Follow [the adaptive graph nodes and trace](docs/AGENTIC_GRAPH.md) to discuss routing, query rewriting, retrieval, grading, tools, grounding, and bounded retries.
3. Use [the citation demo](docs/CITATIONS_AND_PDF_PREVIEW.md) to upload a two-page PDF and explain how a citation opens its original page.
4. Open [the benchmark report](evaluation/BENCHMARK.md) to explain the retrieval-only results and why reranking trades latency for rank quality in the measured synthetic run.
5. Review [the interview guide](docs/INTERVIEW_GUIDE.md) for the five-minute walkthrough, architecture questions, and evidence-based resume bullets.

## Project documentation

- [Final architecture and deployment guide](docs/FINAL_ARCHITECTURE.md)
- [Agent graph and sample execution trace](docs/AGENTIC_GRAPH.md)
- [Citations and PDF preview](docs/CITATIONS_AND_PDF_PREVIEW.md)
- [OCR and failed-upload retry behavior](docs/OCR_AND_RETRY.md)
- [RAGAS evaluation framework](evaluation/README.md)
- [Benchmark methodology and measurements](evaluation/BENCHMARK.md)
- [Testing and release evidence](docs/TESTING.md)
- [LangSmith observability and privacy](docs/OBSERVABILITY.md)
- [Interview guide and project walkthrough](docs/INTERVIEW_GUIDE.md)
