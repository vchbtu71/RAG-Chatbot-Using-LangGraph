# ContextIQ testing guide

## Local commands

Run the complete backend regression suite from the repository root:

```powershell
uv run python -m pytest -q -rs
```

Generate terminal and HTML branch-coverage reports:

```powershell
uv run python -m pytest -q -rs --cov --cov-report=term-missing --cov-report=html:htmlcov
```

The generated `htmlcov/index.html` is local output and is ignored by Git. Coverage is scoped by `.coveragerc` to application modules; tests, virtual environments, benchmarks, datasets, reports and generated files are excluded.

Run frontend component and existing Node tests, then build the production app:

```powershell
cd frontend
npm.cmd test
npm.cmd run build
```

The current component suite uses Vitest, React Testing Library and jsdom. These tests mock API responses and browser APIs; they are not real-browser or end-to-end verification. The existing Node tests continue to exercise the session client.

## Integration and AI evaluation

The ordinary backend suite uses isolated SQLite/local Qdrant test fixtures and mocked external providers. It does not require paid provider calls. The PostgreSQL integration test is opt-in and must only use a disposable database:

```powershell
$env:PHASE1_TEST_DATABASE_URL = "postgresql://user:password@localhost:5432/contextiq_test"
uv run python -m pytest -q tests/test_phase1_postgres.py
Remove-Item Env:PHASE1_TEST_DATABASE_URL
```

Never point this variable at a production database. Redis outage/fallback behavior is covered by unit-level mocks where available; live Redis, Celery worker restart recovery, and hosted PostgreSQL recovery require isolated services and are not established by the default suite.

RAGAS benchmarking is separate from deterministic software tests. Use the evaluation and benchmark instructions in [PERFORMANCE_OPTIMIZATION.md](PERFORMANCE_OPTIMIZATION.md) and the evaluation documentation; provider-backed evaluation may require credentials and incur usage costs. Do not interpret a small diagnostic evaluation as a quality benchmark.

The evaluator uses RAGAS 0.4.4 `ContextPrecisionWithoutReference` when no trusted reference is supplied; that score compares retrieved passages with the query and generated answer and is distinct from reference-based Context Precision. Context Recall and Answer Correctness remain unavailable without a supplied reference. Provider failures are classified from sanitized nested Instructor causes. Transient calls have a 30-second default timeout, at most two explicit retries with capped exponential/`Retry-After` backoff, and at most two concurrent metric calls per API process.

Reliability-fix regression verification (historical): the backend had 156 passed and 1 skipped; the frontend had 20 component tests and 3 Node tests passed. The final-stabilization verification below supersedes those results.

## Final stabilization verification (December 21, 2026)

- Backend: `uv run python -m pytest -q -rs` ? **156 passed, 1 skipped, 0 failed**, 4 warnings, 25.95 seconds; exit code 0. The skipped test is `tests/test_phase1_postgres.py:32`, which requires a disposable PostgreSQL service.
- Frontend: `npm.cmd test` ? **23 passed, 0 failed** (20 Vitest/React Testing Library component tests and 3 Node tests); exit code 0.
- Production build: `npm.cmd run build` ? **passed**, Vite 8.4.0, 1.30 seconds; exit code 0.
- `git diff --check` passed. Local `.env` is ignored and untracked; only example environment files are tracked.
- Local `/api/health` and `/api/ready` both returned HTTP 200; readiness reported database and Qdrant ready.
- A live document answer used `Agentic_RAG_Complete_Comparison.pdf`, returned 5 retrieved contexts, cited that PDF on page 1, and showed verified grounding. Answer-specific response analytics were unchanged after two evaluations: 8.03 seconds, 5,664 input tokens, 549 output tokens, 6,213 total tokens, estimated cost $0.00225891, grounding Verified.
- Real RAGAS without a reference: Faithfulness 0.80 and Answer Relevancy 0.80 completed; Context Precision was rate-limited; Context Recall and Answer Correctness were unavailable as designed. Result: 2/5 metrics scored.
- Real RAGAS with an independently PDF-derived trusted reference: Faithfulness 1.00, Answer Relevancy 0.80 and Context Recall 1.00 completed; Context Precision and Answer Correctness were rate-limited. Result: 3/5 metrics scored. Both runs appear independently in evaluation history. These are single-answer diagnostics, not benchmark data.
- The UI exposed ?Evaluation temporarily rate limited. Retry later.? Provider response headers and live backend log details containing the HTTP status and `Retry-After` value were unavailable, so request-based versus token-based quota is unverified. No further provider retries were made.
- Local `.env` does not configure `REDIS_URL` or `DATABASE_URL`. Live Redis cache hit/invalidation/outage, Celery worker/duplicate-task/restart and PostgreSQL restart persistence checks were therefore not run. The default suite's mocks do not establish live-service properties. Render defines an API web service but no Celery worker.
- Deployment follow-up: Vercel production dashboard showed Ready on commit `05767bd`; the public Vercel URL returned HTTP 200. Render was manually deployed from `05767bd`; public `/api/health` and `/api/ready` returned HTTP 200, with readiness reporting database and Qdrant ready. A hosted temporary guest session and thread were created; a synthetic one-page PDF upload returned HTTP 202 and reached `ready`. The selected-document chat request returned HTTP 503 (`The model provider is busy. Please try again shortly.`), so this hosted smoke did not produce retrievable chunks or citations. The temporary thread/document were deleted and the guest session was revoked. Hosted answer evaluation was not retried because the real RAGAS attempts above were already provider-rate-limited. Full hosted retrieval/citation/evaluation acceptance remains pending provider availability.

## Earlier final-acceptance verification (December 21, 2026)

The latest full local regression run, after correcting selected-document routing when the intent model chose a speculative web path, was:

- Backend: `uv run python -m pytest -q -rs` — **144 passed, 1 skipped, 0 failed**, 4 warnings, 32.28 seconds; exit code 0. The skipped PostgreSQL test requires a disposable database.
- Frontend: `npm.cmd test` — **13 passed, 0 failed** (10 Vitest/React Testing Library component tests and 3 Node tests); exit code 0.
- Production build: `npm.cmd run build` — **passed**, Vite 8.4.0, 1.11 seconds; exit code 0.
- Focused routing regression: `uv run python -m pytest -q tests/test_advanced_retrieval.py::AdvancedRetrievalTests::test_selected_document_question_does_not_take_speculative_web_route` — **1 passed**, exit code 0.

Provider-backed local acceptance used the configured Qdrant and Groq services with a temporary isolated workspace and the two-page `docs/assets/citation-demo.pdf`. Upload returned HTTP 202 and reached `ready` with two chunks. The explicit and vague selected-document questions each used the document route, retrieved two chunks, passed grounding, and cited the uploaded PDF on pages 2 and 1. Snapshot/history verification retained the two source contexts and count. A no-document general question succeeded on retry with route `general`, `retrieval_status=not_performed`, zero chunks, and zero sources. One transient Groq rate limit occurred during a burst; a later request succeeded. Temporary test conversations were deleted.

One real RAGAS evaluation ran on the post-fix explicit document answer's stored snapshot: Faithfulness 1.0, Answer Relevancy 0.990586, Context Precision 0.9999999999, Context Recall 1.0, and Answer Correctness 0.641282. This is a single-answer diagnostic, not a benchmark or an accuracy claim. See [BENCHMARK.md](../evaluation/BENCHMARK.md).

Deployment/browser status after pushing commit `dec225a`: public Vercel home returned HTTP 200; Render `/api/health` returned HTTP 200 and `/api/ready` returned HTTP 404. A hosted guest session and isolated thread succeeded; the two-page demo PDF reached ready with two chunks. Hosted chat returned HTTP 200 but routed the selected-document question to web search, returned five unrelated web citations, and did not include the current route/retrieval-count response fields. Hosted evaluation creation returned HTTP 202, but polling did not verify a completed result before a request timeout. The temporary conversation was deleted. GitHub reported no deployment records/check runs for this commit. This is evidence that hosted acceptance did not reach the current local backend contract; obtain a successful Render deployment before a portfolio release. The Windows browser automation helper failed to start with `The system cannot find the path specified`; no visual browser verification is claimed. Follow the manual checklist below after the deployment is corrected.

The Windows `uv run pytest -q -rs` console-entry invocation first failed collection because the repository root was absent from that invocation's import path. The full suite was rerun with the project-root-safe `uv run python -m pytest -q -rs` command above and passed; this invocation issue was not a test failure.

## Previous coverage measurement

Earlier run recorded on December 21, 2026, after adding the tests described below:

- Backend command: `uv run python -m pytest -q -rs --cov --cov-report=term-missing --cov-report=html:htmlcov`
- Backend result: **130 passed, 1 skipped, 0 failed**, 4 warnings, 116.20 seconds; exit code 0.
- Skipped test: `tests/test_phase1_postgres.py:32`, because a disposable PostgreSQL service was not configured.
- Backend application coverage: **77%** statement/branch combined report (2,494 statements, 492 missed; 688 branches, 163 partial branches). This is the measured overall value from the configured report.
- Frontend command: `npm.cmd test`; **10 passed, 0 failed** (7 Vitest component tests and 3 Node tests); exit code 0.
- Production build: `npm.cmd run build`; **passed**, Vite 8.4.0, 1.61 seconds; exit code 0.
- No standalone lint script is configured, so no lint command was run.

Coverage highlights and remaining critical gaps:

| Module | Coverage |
| --- | ---: |
| `api.py` | 70% |
| `assistant_tools.py` | 93% |
| `document_index.py` | 67% |
| `langgraph_rag_backend.py` | 84% |
| `observability.py` | 79% |
| `workspace.py` | 78% |
| `evaluation/ragas_evaluator.py` | 70% |
| `evaluation/evaluation_service.py` | 83% |

The largest remaining gaps are branches for deployment-specific API startup and dependency failures, document extraction/indexing error paths, optional provider and evaluator failures, and live service interactions. The overall percentage is a diagnostic aid, not a security or production-readiness guarantee.

## Added focused regression coverage

The existing backend suite was extended rather than replaced:

- Retrieved document prompt-injection text is treated as untrusted evidence.
- Invalid tool arguments and citation IDs are rejected.
- Calculator success and safe failure, missing/invalid/failing web search, and missing/successful/failing stock provider paths.
- Celery task acknowledgement/prefetch reliability configuration and dispatch to the existing indexer, with mocked Redis/task execution.
- Existing workspace integration cases already cover cross-workspace upload/preview access, owner-scoped retrieval/deletion, citation persistence, invalid PDF uploads, and no-ready-document abstention. Existing Agentic RAG tests cover bounded grounding retries, failure/abstention, provider tool failures, and citation validation.

Frontend behavioral tests cover direct workspace entry without a full-screen wake-up gate, queued PDF status with an enabled composer, copy response, regeneration without a duplicate user message, stop-response draft/history behavior, document selection/deletion, and evaluation filtering/export controls. API calls and browser clipboard are mocked.

## Manual browser release checklist

These checks need a running local or staging application and are not claimed as automated browser verification:

1. Open the app and confirm the workspace appears directly without a full-screen wake-up gate. If the backend is unavailable, verify the workspace request error is visible and that a later retry/reload can reconnect.
2. Upload a normal PDF; confirm file name/status/progress remain visible through indexing and that the composer and send control remain usable.
3. Select one of multiple ready documents, ask a grounded question, and confirm the response cites the selected document name and page. Deselect/reselect sources and verify scope changes.
4. Verify response copy, regenerate, and stop controls; check that regeneration does not add a duplicate user turn and stop preserves the unsent draft.
5. Delete one document and verify other documents and the current conversation remain available.
6. Open evaluation history, filter by configuration/run where available, and download JSON/CSV. Confirm empty and unavailable-data states are clear.
7. At narrow mobile and desktop widths, inspect navigation, sidebar collapse, document status cards, citations/PDF preview, keyboard focus, and composer visibility.
8. In two separate user sessions, verify a user cannot list, preview, retrieve, or delete another user's documents or conversations.

## Limitations

The suite is predominantly deterministic unit/API testing with mocked providers. It does not replace Playwright-style end-to-end browser coverage, human review, an isolated full PostgreSQL/Redis/Celery deployment, recovery after real worker/process restarts, or hosted LangSmith verification. Maintain those as explicit manual/infrastructure checks rather than marking them passed based on mocks.
