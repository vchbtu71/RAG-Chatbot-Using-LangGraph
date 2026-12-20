# Production backend infrastructure

## Current design

- Workspace users, conversations, documents, usage and rate-limit rows use PostgreSQL when `DATABASE_URL` is configured. Local development falls back to SQLite.
- LangGraph uses `PostgresSaver` with PostgreSQL and `SqliteSaver` locally.
- `workspace.schema_migrations` records baseline schema version 1. Initialization is idempotent and retains existing tables/data. Later schema changes must add a numbered migration and advance this version; do not edit production data manually.
- Redis is optional. It backs retrieval-result cache entries keyed by owner, conversation, ready document IDs/model versions, query and retrieval configuration. Cache read/write failures fall back to normal retrieval. No private answer is cached globally.
- Celery indexing is optional behind `REDIS_URL`. The task reuses the existing document row and `queued` -> `indexing` transition as duplicate-execution protection. Worker settings use late acknowledgement, reject-on-worker-loss, prefetch one and startup broker retries. Without a configured worker, uploads use in-process FastAPI background tasks.
- Chat remains NDJSON. It streams factual activity and only returns the final answer after the graph's grounding path; it is not SSE and should not be described as SSE.

## Startup and environment

API: `uv run uvicorn api:app --host 0.0.0.0 --port $PORT --no-access-log`

Optional worker (only after configuring a managed Redis broker): `uv run celery -A jobs:worker worker --loglevel=INFO --concurrency=1`

Required production environment includes `APP_ENV=production`, `DATABASE_URL`, `FRONTEND_ORIGINS`, `GROQ_API_KEY`, `QDRANT_URL`, and `QDRANT_API_KEY`. `REDIS_URL` is optional unless the Celery worker is enabled. Do not configure a worker without a broker and shared PostgreSQL/Qdrant services. Render currently defines the API service only; a dedicated worker remains future scope and can incur hosting charges. No paid service was provisioned for this phase.

## Migration and rollback

Schema initialization creates missing tables/indexes idempotently and records baseline version 1. Before any future migration, take a managed PostgreSQL backup, test the migration against a disposable database, and verify application compatibility. Rollback means restoring the backup or deploying code compatible with the prior schema; do not drop production tables to roll back. This project does not yet include an automated migration runner or rehearsed hosted restore.

## Verification limits

Relevant local regression command used:

```powershell
uv run python -m pytest -q -p no:cacheprovider tests/test_workspace_api.py tests/test_advanced_retrieval.py tests/test_agentic_graph.py tests/test_evaluation_routes.py tests/test_evaluation_persistence.py
```

The run completed with all tests passing (82 collected by these files); the local PostgreSQL integration case remains opt-in and requires a disposable `TEST_DATABASE_URL`. This verifies SQLite restart initialization and mocked/local behavior, not a managed PostgreSQL restart. No Redis server or Celery worker was provisioned, so broker failure/redelivery/restart semantics remain unverified against a live broker. Evaluation still runs in FastAPI background tasks. NDJSON stream behavior remains covered by existing API tests; client disconnect cancellation is not guaranteed by the current thread-backed producer.

Deferred: dedicated Render worker deployment, durable evaluation jobs, horizontal worker scaling, and SSE migration if required.

## Phase 9 manual release checklist and current verification

### Automated verification run (2026-12-21)

- Backend: `uv run python -m pytest -q -p no:cacheprovider -rs` — **122 passed, 1 skipped, 0 failed, 3 warnings**, 26.19 seconds, exit code 0. The skipped test requires a disposable PostgreSQL service. LangSmith export attempts in this restricted local environment logged connection failures; tracing is opt-in and these did not fail the tests.
- Frontend: `npm.cmd test` — **3 passed, 0 failed**.
- Production bundle: `npm.cmd run build` — **passed**, Vite 8.4.0, 1.41 seconds.

### Configuration and secret review

`render.yaml` remains a native Python API web service with secrets supplied using Render environment variables. `frontend/vercel.json` builds `dist`; `VITE_API_URL` belongs in Vercel project settings. `.env` and `frontend/.env` are not tracked. Do not commit local environment files, tokens, provider keys, test logs, or personal documents. Render does not define a Celery worker; Redis/Celery worker deployment is deferred per current Phase 8 scope.

### Manual staging release checklist

Use a staging deployment and disposable accounts/documents. Do not run destructive integration checks on production data.

1. Confirm Render `/api/health` returns 200 and `/api/ready` returns ready; verify Vercel loads without a persistent wake-up screen on a warm backend.
2. Create two isolated browser sessions. Confirm session expiry/recovery and that one user cannot access the other user's conversation or source preview.
3. Upload a small text PDF, wait for `ready`, ask a document question, and inspect inline citations and the cited PDF page.
4. Upload a second PDF and ask a comparison question. Verify citations identify the supporting document and page for each claim.
5. Ask a general question; confirm it completes independently. During an upload/index operation, verify composer/send remain visible and queued document questions execute after indexing.
6. Exercise a scanned PDF/image only where Tesseract and language data are actually installed. Record unsupported/failed extraction clearly.
7. Verify NDJSON answer completion, provider error behavior, evaluation start/status/results, and that local traces do not contain prompts, documents, answers, credentials, or tokens.
8. For PostgreSQL restart persistence, Redis outage/invalidation, Celery redelivery/worker restart, and client-disconnect cancellation, use isolated staging services; these remain unverified locally.
9. Confirm CORS contains only the deployed HTTPS frontend origin, secrets are configured only in hosting settings, and take a managed database backup before release.

### Release boundary

Automated backend/frontend checks pass, but hosted browser verification, isolated PostgreSQL integration, Redis/Celery worker recovery, hosted LangSmith ingestion, scanned-document quality, and production backup/restore remain manual checks. This is not a claim of full production readiness. Further PDF latency work and deferred infrastructure features remain out of scope.
