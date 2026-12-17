# Phase 1 independent QA review

**Status: NOT READY FOR NEXT PHASE.** Local implementation and regression checks passed. The staged Google browser flow, hosted Qdrant checks and managed PostgreSQL restart test are required for final sign-off. They were outside the available local configuration. No next-phase work or container changes were made.

## Requirements and acceptance criteria

| Requirement | Result and evidence |
| --- | --- |
| 1. Google sign-in | Implemented in `google_signin.py`. Authorization code with PKCE, browser-bound state, signed token validation through google-auth, nonce and verified email checks, and a single-use frontend handoff. Tests use fixture signing certificates and simulated Google responses. Live provider integration is pending. |
| 2. Secure sessions | `workspace.py::token/principal/revoke_session` implement hashed opaque bearers, a 12-hour lifetime and server-side revocation. Tests confirm unauthenticated, invalid, expired and revoked sessions return 401. The frontend stores the token in tab-scoped session storage. |
| 3. Durable identities and ownership | PostgreSQL stores users, Google subject mappings, sessions, threads and document originals in production. Local PostgreSQL exercised the real workspace schema and PostgresSaver. Persistence through a managed staging restart is pending. |
| 4. Per-resource authorization | The protected router and evaluation dependencies enforce conversation ownership. Tests cover cross-user chat, upload, history, evaluation, preview, feedback, retry and deletion rejection, plus authorized operation. |
| 5. Server-derived user ID | The session is the identity source. `api.py::run_turn` passes that identity to the graph. No protected route uses a frontend-supplied owner field to choose the actor. |
| 6–7. Qdrant payload and filters | `document_index.py::index_document/doc_filter/search/remove_vectors` require user, thread and document IDs. The retrieval cache includes the owner. Local Qdrant tests confirm unrelated and legacy points are excluded and only the matching owned point is deleted. Hosted collection verification is pending. |
| 8. Isolation across data stores | API tests cover two users, separate conversations and snapshots, protected PDF previews and mutation rejection. The PostgreSQL integration case exercises upload, authorized retrieval, checkpoint access, deletion and logout through FastAPI. |
| 9. Safe legacy migration | `migrate_legacy.py` requires explicit assignment and defaults to a dry run. A verified source-owner check or explicit pre-auth source declaration is required for external backups. Tests verify repeatability, reject owner replacement and prove rollback of an interrupted PostgreSQL checkpoint import. Historical backups and ownership must be verified before an actual migration. |
| 10. CORS, secrets and expiry | Exact configured origins, production HTTPS origin validation, restricted CORS headers and methods, server-side secrets, OAuth handshake cookie controls and no-store API responses. Frontend and backend environment examples remain free of credentials. The restricted CORS and credential redaction tests passed. |
| Frontend and backward compatibility | The existing React layout and themes remain. Sign-in, sign-out, profile and owner-scoped history are present. Existing usernames continue to work, and saving a guest account preserves the original conversation owner. Two frontend session tests passed with browser APIs mocked. Old JWTs require reauthentication by design. |
| Runbook and configuration | `README.md` and `.env.example` describe native staging setup and safe migration. Dependencies and the native Render blueprint were inspected. This QA change needed no dependency or blueprint change. |

## Defects corrected

- Removed submitted values from validation errors, including malformed passwords and OAuth handoff verifiers. Broadened Git ignore rules for local environment files while preserving tracked examples.
- Tightened callback URL validation and preserved the legitimate handshake cookie when an invalid callback fails to match an active flow.
- Moved the active conversation pointer into tab-scoped storage and reload the workspace on session expiry to discard pending responses and streams.
- Made external migration checkpoint writes atomic with the PostgreSQL owner and original records. Added explicit source confirmation, deterministic treatment of duplicate IDs and an assignment log. Closed the SQLite source connection on success and failure.
- Explicitly opened the checkpoint connection pool to avoid relying on a deprecated default. Added API, browser-client and PostgreSQL regression coverage.

Files changed during this review: `.gitignore`, `.env.example`, `README.md`, `api.py`, `google_signin.py`, `langgraph_rag_backend.py`, `migrate_legacy.py`, `frontend/src/App.jsx`, `frontend/src/client.js`, `frontend/tests/auth-client.test.mjs`, `tests/test_workspace_api.py`, `tests/test_phase1_postgres.py` and this report. The worktree also contains Phase 1 and earlier upgrade changes.

## Commands and outcomes

From the repository root unless specified. Ruff and mypy tooling was fetched into ignored local tooling directories. Project dependency files are unchanged by that installation.

| Command | Observed result |
| --- | --- |
| `.venv/Scripts/python -B -m unittest discover -s tests -q` | 47 discovered, 46 passed, 1 PostgreSQL case skipped without the test DSN. |
| `.venv/Scripts/python -B -m unittest discover -s tests -v` with `PHASE1_TEST_DATABASE_URL=postgresql://contextiq@127.0.0.1:54918/postgres` | 46 passed, including the PostgreSQL end-to-end API and atomic migration case. Test database was an isolated local PostgreSQL 18.1 cluster. |
| `node --test tests/auth-client.test.mjs` from `frontend` | 2 passed. |
| `npm.cmd run build` from `frontend` | Passed. Vite compiled the production bundle. |
| `uvx --offline --from ruff ruff check --select E9,F63,F7,F82 api.py google_signin.py workspace.py document_index.py langgraph_rag_backend.py migrate_legacy.py tests/test_workspace_api.py tests/test_phase1_postgres.py` | Passed. This targeted lint check covers parsing and critical correctness rules. |
| `uvx --offline --from mypy mypy --python-executable .venv/Scripts/python.exe --follow-imports=silent --ignore-missing-imports --check-untyped-defs --cache-dir .data/mypy-cache google_signin.py workspace.py migrate_legacy.py` | Passed on three core modules. No repository-wide Python type or frontend TypeScript configuration exists. |
| `node --check frontend/src/client.js` | Passed. |
| `uv lock --check --offline` | Passed, 159 packages resolved. |
| `git -c core.safecrlf=false diff --check` | Passed. |
| `git check-ignore .env.local .env.production frontend/.env.local` | All listed paths are ignored. |

The first PostgreSQL integration run failed during Windows temporary-file cleanup because the importer left the source SQLite handle open. The rerun passed after adding deterministic connection closure. The initial mypy run found three optional-value violations in the Google flow. The rerun passed after those fixes. Initial offline tooling discovery was blocked by a missing local tool cache. Subsequent lint and type-check runs passed with the tools installed.

## Staging sign-off

1. Deploy the same reviewed revision to a native Render staging backend and Vercel staging frontend. Configure the managed PostgreSQL URL, a staging Qdrant collection, Groq credentials, exact CORS origins and a Google web client. Register the exact Render callback ending in `/api/auth/google/callback`. Configure two Google test accounts. See [README.md](../README.md).
2. Confirm an unauthenticated `GET /api/threads` returns 401. Sign in as A and B using separate browser profiles. A uploads a PDF, asks a question, opens the cited page and starts an evaluation. Check the response and snapshot in A.
3. With B's session, request A's history, message endpoint, document preview, evaluation snapshot and deletion. Expect 404 for each and no A conversation in B's list. Confirm A's records still exist.
4. Log out A. A replay of the old staging session should return 401. Sign back in, restart Render and confirm A's conversation and original PDF preview persist while B remains isolated. If staging is expected to preserve evaluation history across restarts, test that independently with durable evaluation storage.
5. If legacy data is present, dry-run an explicitly verified test migration, apply it in staging, and repeat the cross-account checks. Ensure an unrelated test account receives no legacy data.

## Known limits and blockers

- The Google issuer and browser redirects, managed database connectivity and restart behavior, and hosted Qdrant deployment have not been verified live. Provider calls in local integration tests were mocked; database and local Qdrant operations were real.
- PostgreSQL is required in production. SQLite remains a development fallback and still stores evaluation history separately. Durable staging evaluation storage must be configured to prove recovery across restarts.
- Legacy vector payloads lack owner metadata. They remain excluded from online retrieval and online scoped deletion until reindexed or handled through a reviewed administrative cleanup.
- Browser session storage limits persistence to one tab and is readable by scripts on the application origin. Production TLS and browser-side script controls remain important.
- PostgreSQL uses its text-search ranking for the lexical branch while SQLite keeps FTS5 BM25. Evaluation benchmark work was outside this review.

Suggested commit message: `fix(auth): harden Phase 1 sessions and legacy migration`
