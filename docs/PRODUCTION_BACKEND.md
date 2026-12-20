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
