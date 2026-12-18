# ContextIQ repository audit and implementation roadmap

Audit date: 2026-12-17. This is a read-only application audit of the current local working tree. It supersedes stale baseline details in the earlier `IMPLEMENTATION_PLAN.md` where they conflict with source code. No application code was changed for this audit. The working tree already contains uncommitted changes, including the requested Google OAuth removal; the checked commit is `08203c2` on `main`.

Post-audit update (2026-12-19): the no-GitHub-Actions requirement is now applied by deleting `.github/workflows/ci.yml`. Tests and native Render/Vercel releases are performed manually. Other statements below describe the 2026-12-17 audit snapshot and may predate subsequent implementation.

## Scope and evidence

Inspected repository files, dependency manifests and lockfile, API and workspace implementation, LangGraph nodes and tools, ingestion and retrieval, evaluation, frontend integration, native deployment configuration, Git history/status, and tests. The local runtime is Python 3.12.13, Node 24.11.1, FastAPI 0.165.0, LangGraph 1.2.11, LangChain Core 1.9.1, LangChain Groq 1.1.3, qdrant-client 1.20.0, FastEmbed 0.9.1, RAGAS 0.4.4, LangSmith 0.16.9, psycopg 3.3.10, Redis 8.2.1, Celery 5.7.0, PyMuPDF 2.2, python-docx 1.2.0 and openpyxl 3.1.5. `pytest` is not declared or installed in the checked environment. Verify installed APIs again before upgrading any package.

The local baseline and working tree are not the same: `git status` shows changes to `.env.example`, `README.md`, API/auth code, frontend, docs, dependency files, and tests, plus deletion of `google_signin.py`. This audit treats those working-tree changes as the current implementation, not as changes already present on GitHub or deployed on Render/Vercel. Credentials in `.env` were not read or reproduced.

## Repository map

| Area | Main files | Current responsibility |
| --- | --- | --- |
| API and lifecycle | `api.py`, `main.py` | FastAPI routes, auth, uploads, preview, chat streaming, usage and analytics. Render entrypoint is `api:app`. |
| Agent and tools | `langgraph_rag_backend.py`, `assistant_tools.py` | LangGraph state, routing, RAG retry/validation, Groq and allowlisted web/calculator/stock tools. |
| Ingestion and retrieval | `document_index.py`, `workspace.py`, `jobs.py` | Parsing, chunking, Qdrant vectors/search, owner filtering, storage, optional Redis cache/Celery. |
| Evaluation | `evaluation/` | RAGAS metrics, exact answer/context snapshots, evaluation routes and retrieval benchmark. |
| Frontend | `frontend/src/`, `frontend/package.json` | React chat, upload, sources/PDF preview, feedback, analytics and evaluation UI. |
| Configuration and deployment | `pyproject.toml`, `uv.lock`, `.env.example`, `render.yaml`, `frontend/vercel.json` | Python/npm dependencies, native Render API and Vercel frontend configuration. |
| Tests | `tests/`, `frontend/tests/` | Python tests are `unittest.TestCase`; browser client tests use Node's built-in test runner. A disposable PostgreSQL integration test is skipped unless configured. |
| Documentation | `README.md`, `docs/`, `evaluation/README.md` | Setup, deployment, RAG evaluation and earlier roadmap. Interview guide is not present. |

There is no Docker/Kubernetes deployment configuration. At audit time, `.github/workflows/ci.yml` ran tests/build on push and pull request; it has since been removed to meet the no-GitHub-Actions constraint. Render/Vercel deployments remain native; use documented manual deploy and verification steps.

## Current architecture

```mermaid
flowchart LR
  UI[React on Vercel] -->|Bearer session, JSON, upload, NDJSON| API[FastAPI on Render]
  API --> WS[Workspace store: PostgreSQL in production, SQLite locally]
  API --> LG[LangGraph]
  LG --> CP[PostgresSaver or SQLite checkpointer]
  LG --> R[Query rewrite, dense/sparse retrieval, RRF, rerank]
  R --> Q[Qdrant Cloud or local Qdrant]
  R --> WS
  LG --> G[Groq]
  LG --> T[Tavily, calculator, Alpha Vantage]
  API --> EV[Separate SQLite evaluation store + RAGAS]
  LG -. opt-in .-> LS[LangSmith tracing]
  API -. optional Redis URL .-> RC[Retrieval cache]
  API -. optional Redis URL .-> CW[Celery worker; not configured in render.yaml]
```

## Current LangGraph

```mermaid
flowchart TD
  S([Start]) --> I[route: free-text route label]
  I -->|documents or resume| RW[rewrite / resolve follow-up]
  I -->|chat, web, calculator, stock| C[converse / selected tool]
  RW --> R[retrieve]
  R --> RG[grade document relevance]
  RG -->|relevant| A[generate cited answer]
  RG -->|insufficient| N{retry available?}
  A --> V[validate citation indices and grounding]
  V -->|pass| F[finish]
  V -->|fail| N
  N -->|yes| RW
  N -->|no| AB[abstain]
  C --> E([End])
  F --> E
  AB --> E
```

`langgraph_rag_backend.py::build_graph` wires these nodes. The document/resume branch has a bounded two-attempt loop. Routing is an LLM prompt that expects one plain-text route string, not a schema-validated intent object. The document relevance and grounding judges also parse plain YES/NO strings. The tool/chat branch does not run the document citation/grounding validator.

## Feature status

| Capability | Status | Source evidence and audit notes |
| --- | --- | --- |
| Existing React application and native hosting | Implemented locally | `frontend/src/App.jsx`, `frontend/src/client.js`, `render.yaml`, `frontend/vercel.json`. Latest local Vite build passed earlier in this turn history. Hosted revision and current Render/Vercel settings are unverified. |
| Automatic personal workspace and isolation | Partially implemented | Current uncommitted `api.py::session`, `workspace.py::token/principal/check_owner`, `api.py::own_thread` routes and Qdrant metadata filters issue random bearer sessions with a 12-hour lifetime and owner-scope threads/documents/evaluations. The frontend creates a session per tab. There is no durable user sign-in or recovery; a new session after expiry cannot reopen the old owner workspace. Historical Google data is not dropped. Username/password API endpoints remain but are not exposed in the current UI. |
| Conversation memory | Implemented locally; hosted durability unverified | `langgraph_rag_backend.py::chatbot` selects PostgresSaver with `DATABASE_URL`, otherwise SQLite. `workspace.py::initialize` requires PostgreSQL in production. Live restart and backup/restore on Render have not been verified. |
| Dense baseline retrieval | Implemented | `document_index.py::search(..., basic=True)` uses dense retrieval and records model, page/chunk metadata and latency. Benchmark baseline uses the same 50 query/reference cases. Chunking is currently hard-coded at 1,000 characters with 160 overlap. |
| Hybrid search, BM25-compatible sparse vectors, RRF and cross-encoder | Implemented locally; cloud behavior unverified | `document_index.py::ensure_collection/index_document/search/reciprocal_rank_fusion` uses Qdrant named `dense` and `sparse` vectors, user/thread/document filters, hashed-token sparse vectors with Qdrant IDF modifier by default, RRF, deduplication and configurable reranking. Default reranker is local MiniLM; errors fall back to fused order. Qdrant Cloud deployment with the current collection/model is not verified in this audit. |
| Follow-up query rewriting | Implemented | `langgraph_rag_backend.py::needs_context_rewrite/rewrite` skips clear standalone questions and validates `QueryRewrite` structured output. Retry rewrite is bounded. |
| Structured intent classification | Partially implemented | `langgraph_rag_backend.py::route` requests a plain route label, checks an allowlist and falls back to documents/chat. Convert to a Pydantic/JSON schema with explicit confidence/invalid-output policy before claiming structured classification. |
| Retrieval relevance, grounding and abstention | Partially implemented | `grade`, `validate`, `next_step` and `abstain` provide relevance grading, citation-index checking, LLM grounding judgement, two attempts and abstention for document/resume routes. The judges are free-text booleans; citation references being valid does not prove every sentence has a citation. Tool/web output has no equivalent evidence validation. This is not a guarantee against hallucinations. |
| Multi-document question answering and citations | Implemented locally; broader provenance partial | Search is scoped to all ready documents in one thread; sources retain document/chunk/page/name/rank/scores. `api.py::preview` returns protected PDF page previews. `WorkspaceTools.jsx::Sources` displays evidence. Spreadsheet, DOCX, website and OCR citations do not yet have equally precise native preview locators. |
| Ingestion formats and Docling/OCR | Partially implemented | `document_index.py::parse` handles PDF, DOCX, CSV, XLSX, image, TXT/Markdown and HTML. PDF uses PyMuPDF and table extraction; DOCX/OpenPyXL/Pandas-compatible CSV logic and BeautifulSoup are used. Tesseract OCR is called for image/scanned PDF pages but the executable is external and not provisioned by `render.yaml`; availability on Render is unverified. Docling is not installed. Mixed text/image scans and complex layouts lack broad fixture coverage. |
| RAGAS answer evaluation | Implemented per saved answer | `evaluation/evaluation_metrics.py`, `ragas_evaluator.py`, `evaluation_service.py`, routes and UI cover faithfulness, answer relevancy, context precision/recall and correctness, with exact captured contexts and missing-reference metrics marked unavailable. Persistence is a separate SQLite store, not PostgreSQL, so hosted restart durability is unverified. |
| Reproducible benchmark | Partially implemented | `evaluation/benchmark_cases.json` has 50 questions over synthetic manuals; `evaluation/benchmark.py` pairs dense, hybrid and reranked retrieval. `evaluation/retrieval_results.json` and `evaluation/BENCHMARK.md` contain retrieval-only measured results. No 50-question full adaptive-answer/RAGAS run with per-stage token/cost/error/abstention metrics has been recorded. The older `docs/IMPLEMENTATION_PLAN.md` reports different latency numbers than the newer benchmark report; reconcile to one artifact before quoting metrics. |
| Token/cost/latency analytics | Partially implemented | `api.py::run_turn/analytics` records aggregate answer latency and token usage and computes price estimates only when rates are configured. Retrieval latency is captured per context. There is no verified per-node/per-tool token-cost ledger or hosted load/cost result. |
| LangSmith observability | Partially implemented/configured; live traces unverified | `langchain`/LangSmith are installed and `.env.example` exposes opt-in `LANGSMITH_TRACING`, API key and project settings. Render manifest sets tracing false. `progress` events expose activity labels but not node start/end timings. No trace screenshot/export or correlation test is in the repo. Traces can include private document text unless redacted. |
| Real-time activity and response streaming | Partially implemented | `api.py::send/run_turn` emits NDJSON activity/final response; direct chat tokens stream via `progress`. Document RAG usually emits phase activity then the final validated answer, not token-by-token draft output. Activity is not persisted as a trace artifact. |
| Reliability/background processing | Partially implemented | `api.py::dispatch_index` uses in-process background tasks by default and can dispatch Celery if `REDIS_URL` is set; `jobs.py` defines the task. Render manifest does not provision/configure a worker. Retrieval cache is optional Redis. No durable job queue/restart reconciliation is demonstrated. Keep these optional; add no worker unless measured workload/hosting requires it. |
| Prompt-injection protection | Partially implemented | The graph prompt treats evidence as untrusted and restricts tools/routes; retrieved documents are not allowed to supply tool inputs. These are prompt/policy controls and need adversarial fixtures for direct, retrieved, web and file content. No absolute prevention claim is justified. |
| Automated testing | Partially implemented against requested test framework | Local evidence from the prior verification run: `python -m unittest discover -s tests -v` reported 59 passing, 1 PostgreSQL-only skip; `node --test frontend/tests/auth-client.test.mjs` reported 3 passing; `npm --prefix frontend run build` passed; `uv lock --check --offline` passed. Python tests are unittest, not Pytest; `pytest` is absent from `pyproject.toml` and the checked environment. Existing GitHub Actions workflow violates the no-Actions constraint. Provider/live-service tests are mocked or not run. |
| Interview guide and verified resume content | Missing | No project-specific AI Engineering interview guide exists. Existing benchmark data is retrieval-only and synthetic; future resume bullets must not claim generalized gains or hosted production metrics. |

## Proposed architecture

```mermaid
flowchart LR
  UI[React: chat, documents, citations, evaluation] --> API[FastAPI: sessions, isolation, APIs, NDJSON]
  API --> PG[PostgreSQL: users/sessions, ownership, chat checkpoints]
  API --> LG[LangGraph: validated state and policy routing]
  LG --> RET[Adaptive RAG: rewrite, Qdrant dense+sparse, RRF, rerank]
  RET --> Q[Qdrant Cloud: owner/thread/document filtered vectors]
  RET --> PG
  LG --> TOOLS[Allowlisted web/calculator/stock tools]
  LG --> GROQ[Groq generation and structured decisions]
  API --> EVAL[RAGAS: paired answer and retrieval evaluation]
  EVAL --> PG
  LG -. opt-in, redacted .-> LS[LangSmith correlated node/tool traces]
  API --> RENDER[Render native Python]
  UI --> VERCEL[Vercel native React]
```

PostgreSQL is the durable source for conversations and evaluation snapshots/results. Redis/Celery remain optional and should be retained only if measured indexing latency/concurrency and the available native hosting resources justify a separately provisioned worker. No Docker, Kubernetes, GitHub Actions, or automated deployment workflow is part of the target.

## Proposed LangGraph

```mermaid
flowchart TD
  S([Start]) --> IC[Schema-validated intent + policy checks]
  IC -->|document/resume| RW[Context-aware rewrite or original query]
  IC -->|web/tool/chat| TP[Policy-approved tool/chat branch]
  RW --> DS[Authorized dense and sparse Qdrant search]
  DS --> F[RRF + deduplication]
  F --> X[Configurable cross-encoder reranking]
  X --> G[Structured relevance/evidence grade]
  G -->|insufficient| B{Bounded retry budget?}
  G -->|relevant| GEN[Generate with per-claim citations]
  GEN --> V[Validate citation ids, support, and answer coverage]
  V -->|pass| OUT[Final answer + cited evidence]
  V -->|fail| B
  B -->|yes| RW
  B -->|no| AB[Abstain and report missing evidence]
  TP --> TV[Validate tool outcome and source metadata]
  TV --> OUT
  OUT --> E([End])
  AB --> E
```

The proposed graph refines an existing graph; it is not a greenfield replacement. Every conditional branch should have typed state, a finite retry count and tests for provider errors, invalid structured output, empty evidence and unauthorized inputs.

## Phased implementation roadmap

No next phase should start before the previous phase's local acceptance checks pass. All releases remain manual and use native Render/Vercel deploys.

| Phase | Work and files | Risks/dependencies | Acceptance criteria |
| --- | --- | --- | --- |
| **0. Audit baseline and manual release policy** | Maintain this audit; update `README.md`, `docs/IMPLEMENTATION_PLAN.md`, `.env.example` and manual runbook to match the local tree. Remove the existing `.github/workflows/ci.yml` because Actions are prohibited. | Current working-tree changes are uncommitted and hosted revisions/settings are unknown. Keep secrets out of the audit. | A reviewer can identify commit vs local changes; no Actions/Docker/Kubernetes deployment path remains; manual Render/Vercel steps are reproducible. |
| **1. Session and ownership verification** | `api.py`, `workspace.py`, `frontend/src/client.js`, `tests/`. Preserve the requested automatic “Workspace · Personal account” UX; test session expiry, new-tab behavior, and document/thread/evaluation/Qdrant isolation. Document lack of account recovery and safe handling of legacy Google-owned records. | Anonymous per-tab sessions do not provide account recovery. No user or document data may be reassigned automatically. | Unauthenticated/expired requests fail; distinct users cannot access each other's threads, files, previews, vector search, feedback or evaluation snapshots; current static badge remains. |
| **2. Agent routing and validation** | `langgraph_rag_backend.py`, `assistant_tools.py`, `tests/`. Replace route/judge plain strings with supported schema-validated output; add explicit route confidence/fallback and branch output contracts. Validate citations per claim and tool evidence without claiming certainty. | Verify structured output against installed Groq/model API; malformed outputs and extra calls add latency/cost. | Tests cover documents, resume, web, calculator, stock, chat, no documents, prompt injection, invalid route/judge responses, citations, provider outage and bounded retry/abstention. |
| **3. Document intelligence and citations** | `document_index.py`, `api.py`, frontend source components, parser fixtures. Test PDF mixed pages/scans, DOCX, CSV/XLSX, HTML, images and multi-document comparisons. Evaluate Docling only on a representative fixture set; retain current parsers if Docling does not improve extraction reliably. | Tesseract binary/language data are not provisioned on Render; large/complex files may exceed memory/time limits. Docling adds a large dependency/model footprint. | Every supported format has a fixture and clear error path; page/sheet/URL provenance maps to source UI; two-document answer shows attributable evidence from both documents; hosted OCR availability is explicit. |
| **4. Evaluation and benchmarking** | `evaluation/benchmark.py`, `benchmark_cases.json`, `evaluation/persistence.py`, RAGAS service and reports. Keep retrieval benchmark; add reproducible paired full-answer benchmark with same generator/model/prompt and the actual adaptive graph. Expand cases for follow-ups, comparisons, no evidence, exact names/numbers and adversarial files. | LLM judge variability, provider quota/cost, synthetic corpus bias. Never combine retrieval-only and answer-quality results or invent metrics. | At least 50 paired questions report inclusion/errors, retrieval hits/ranks, RAGAS scores, abstention rate, latency percentiles, input/output tokens and rate-versioned cost per query. Raw per-case output and command/config are saved; no claim without a run. |
| **5. Observability** | `api.py`, graph, retrieval, jobs/evaluation, `.env.example`, manual trace runbook. Add request/run IDs, structured node/tool start/end/error/latency, model usage and redaction controls; validate LangSmith on a synthetic workspace with tracing opt-in. | LangSmith credentials and data retention are external; traces may expose personal or document data. | One successful and one failed synthetic request correlate across API, graph, retrieval, tool and evaluator; node/tool timing and errors are visible; hidden-input/output mode is verified; tracing-off behavior remains usable. |
| **6. Persistence and native runtime reliability** | `workspace.py`, `evaluation/persistence.py`, `api.py`, `jobs.py`, `render.yaml`. Align evaluation persistence with PostgreSQL or document tested persistence; add graceful restart/index reconciliation and health/readiness boundaries where needed. Keep in-process indexing unless load evidence justifies Redis/Celery. | Render free-tier disk/restart/RAM constraints, external DB quota, worker cannot share ephemeral local blobs. | Restart preserves chats, source files, evaluations and ownership; interrupted indexing is recoverable; no cross-user cache leakage; manual backup/restore and rollback are documented and exercised. |
| **7. Pytest and regression coverage** | Convert/adapt `tests/` to Pytest, add fixtures and dependency, keep local deterministic mocks and opt-in disposable PostgreSQL/Qdrant tests. Do not add CI/CD or Actions. Add manual release verification commands to README. | Existing unittest suite should remain behaviorally equivalent; real provider tests are costly and should not run by default. | `pytest` runs locally from a clean dependency install; retrieval, graph, authorization, evaluation, parsing and failure fixtures pass; live-service tests are explicitly opt-in; Vite build passes manually. |
| **8. Portfolio documentation** | `README.md`, new `docs/AI_ENGINEERING_INTERVIEW_GUIDE.md`, verified benchmark report. Add current/proposed diagrams, ingestion/query sequence, trade-offs, interview questions and answers, and resume bullets with evidence links. | Avoid overstating synthetic local scores, unverified provider traces, or production reliability. | A reader can reproduce key results and manually deploy; resume claims are tied to checked code, tests and actual measured benchmark files. |

## Manual verification commands

Run after installing dependencies; commands do not deploy or contact providers unless an opt-in integration flag is configured:

```powershell
uv sync --frozen
uv run pytest -q
npm --prefix frontend ci
npm --prefix frontend run build
uv run python -m evaluation.benchmark --limit 50 --output evaluation/retrieval_results.json
```

Deployment remains manual: verify Render environment and database/Qdrant connectivity; use Render's manual deploy; verify `/api/health`; deploy the frontend through Vercel's native project interface; then follow two-profile isolation, upload/query/citation, expired-session and evaluation checks from the runbook. Do not paste credentials into logs or commit them.

## Audit uncertainties

- Render and Vercel dashboards, current live commit, environment values, provider quota and production data were not inspected in this audit.
- Hosted Qdrant current/new collection behavior, Render Tesseract/model memory, PostgreSQL restart durability and LangSmith trace redaction are not established by local tests.
- The benchmark reports synthetic local CPU retrieval measurements only. Full RAGAS answer quality, production latency, token cost and generalized accuracy improvement are not established.
- This repository audit does not authorize automatic reassignment/deletion of legacy data or external production deployment.
