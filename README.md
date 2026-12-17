# ContextIQ

ContextIQ is an adaptive document research assistant. Upload several documents, ask questions across them, and open cited PDF pages beside an answer. The app keeps the original React themes and supports English and Roman Hinglish.

## Run locally

1. Copy `.env.example` to `.env` and set `GROQ_API_KEY`. Set `TAVILY_API_KEY` to enable web search and website imports.
2. Run `uv sync --frozen` from the repository root. Use Python 3.12 and Node.js 20.19 or later.
3. Start the API with `uv run uvicorn api:app --host 127.0.0.1 --port 8000 --no-access-log`.
4. In `frontend`, run `npm ci` and `npm run dev`. Open the URL Vite prints. To serve the compiled UI directly from FastAPI, run `npm run build` and open port 8000.

The first document upload downloads the BGE embedding model. The first hybrid search downloads the BGE cross-encoder. Configure `FASTEMBED_CACHE_PATH` to reuse downloads. Install Tesseract with English language data to index images and scanned pages locally.

## Use the workspace

Attach one or more PDF, DOCX, XLSX, CSV, TXT, Markdown, HTML, PNG, JPEG or WebP files. The **Documents** panel tracks queued, indexing, ready and failed states. It also accepts public HTTPS pages via Tavily. When uploads are ready, ask a question or compare documents. Numbered sources include passage text and page previews for uploaded PDFs.

Use **Sign in with Google** to open your workspace. Existing username accounts can still sign in. Guest sessions are opt-in on the screen and enabled by default only in development. Sign-in derives ownership from a server-issued session. Sessions expire after 12 hours, are stored as digests on the server, and are revoked on sign-out. The browser keeps its opaque bearer and active conversation ID in tab-scoped session storage. An expired session clears and reloads the workspace. Chat history, uploads, previews, feedback and evaluations require an authorized session.

**Workspace analytics** shows measured latency, token usage, evidence counts, feedback and available RAGAS scores. Estimates in USD appear when `MODEL_PRICES_JSON` provides rates per million tokens. Evaluation uses the original answer and retrieved passages. Supply a reference answer in the evaluation panel for context precision, recall and answer correctness.

For GPT-OSS 120B, the published pay-as-you-go rate example is `MODEL_PRICES_JSON={"openai/gpt-oss-120b":[0.33,0.71]}`. Use rates for your own Groq plan. The estimate uses standard input pricing for all input tokens. [Groq model pricing](https://console.groq.com/docs/model/openai/gpt-oss-120b)

## Architecture

```mermaid
flowchart TD
    UI[React workspace] --> API[FastAPI and session ownership checks]
    API --> LG[LangGraph routing]
    LG --> RE[Query rewrite and evidence search]
    RE --> Q[Qdrant BGE embeddings]
    RE --> F[SQLite FTS5 BM25]
    Q --> R[Reciprocal rank fusion and BGE reranking]
    F --> R
    R --> V[Evidence relevance, generation and citation checks]
    V -->|Retry once| RE
    V --> API
    LG --> G[Groq, Tavily and calculator]
    LG --> P[PostgreSQL checkpoints or local SQLite]
    API --> J[Celery document indexing via Redis]
    J --> Q
    J --> F
    API --> E[RAGAS evaluation and usage records]
```

LangGraph routes among document, resume, web, calculator, stock and general chat requests. For document questions it rewrites the query, searches, grades evidence, generates an answer and checks citations and grounding. If the second attempt also fails, it abstains. The browser receives actual node activity over NDJSON and streams generated conversational text. Cited answers appear after validation. Text from retrieved data is treated as evidence and cannot supply tool arguments.

Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY` and `LANGSMITH_PROJECT=contextiq` to trace graph nodes, tool calls, LLM latency and errors. Trace payloads can include conversation and evidence text. Set `LANGSMITH_HIDE_INPUTS=true` and `LANGSMITH_HIDE_OUTPUTS=true` when traces should omit that content. [LangSmith trace setup](https://docs.langchain.com/langsmith/trace-with-langgraph)

## Deploy

Deploy with Render's native Python service from `render.yaml` and the Vite frontend from `frontend` to Vercel. Set `VITE_API_URL` in Vercel. On Render set `DATABASE_URL` to your managed PostgreSQL connection string with TLS enabled, `FRONTEND_ORIGINS` to your exact Vercel origin, and the Google settings below. Production identity, session, thread ownership, original files, and checkpoints use PostgreSQL. With PostgreSQL the lexical leg uses PostgreSQL text search and the local SQLite leg keeps BM25. Keep `EVALUATION_DB_PATH` on durable storage for evaluation history across redeploys. Native indexing runs in process unless a separately configured worker and Redis are available.

### Google sign-in configuration

1. In Google Cloud, create an OAuth client of type **Web application** and configure the consent screen. Add your test accounts if the app is in testing mode.
2. Add the exact backend redirect URI, such as `http://localhost:8000/api/auth/google/callback` for development and `https://your-api.onrender.com/api/auth/google/callback` for Render. If the frontend is Vercel, the callback still belongs to the backend.
3. Set `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GOOGLE_REDIRECT_URI`, and `AUTH_FRONTEND_URL` on the backend. Use `http://localhost:5173` locally or the exact HTTPS Vercel origin in production. Include that same origin in `FRONTEND_ORIGINS`. Never put the secret in a Vite variable.
4. Open the frontend and select **Sign in with Google**. The callback validates state, PKCE, Google's signed ID token, nonce and verified email. A single-use ticket bound to the originating tab issues the application session. A new Google account creates a separate workspace. Email matches never link existing accounts automatically.

### Verify with two accounts

1. Open the app in two independent browser profiles. Sign in to each with a different Google test account and confirm the profile names. In the first, create a chat and upload a PDF. Ask a question, open its cited preview and start an evaluation if the evaluator is configured.
2. In the second profile, confirm the first account's conversation is absent. Use that account's authenticated browser requests to try the first account's thread history, message, document preview, evaluation snapshot and delete URLs. Each must return `404`. A request like `curl -i https://your-api.onrender.com/api/threads` without a session must return `401`.
3. Sign out in the first profile and reload. The chat should disappear until sign-in. A replay of the revoked bearer should return `401`. The automated suite also tests expired sessions and OAuth callback/ticket replay.
4. Sign in again, confirm the same chat and cited answer are available, then repeat after restarting the backend against the same managed database. Confirm evaluation history separately if durable evaluation storage is configured.

### Existing conversations

Old browser JWTs no longer authenticate. Sign in again with existing credentials on the original store. Moving to PostgreSQL starts with a new workspace catalog. Preserve backups of the SQLite workspace, checkpoints, evaluation store and Qdrant collection before changing the connection string.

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

Set `PHASE1_TEST_DATABASE_URL` to a **disposable test database** to include the PostgreSQL integration case. It uses an isolated temporary schema and exercises authenticated ingestion, retrieval, checkpoint access, deletion, revocation and a simulated failure during legacy import. The provider and embedding models are mocked in this test. Use the two-account staging checks to verify real Google, Groq and Qdrant Cloud behavior.

The [benchmark report](evaluation/BENCHMARK.md) compares dense and hybrid retrieval on 50 labeled questions. The [evaluation guide](evaluation/README.md) describes the RAGAS metrics.
