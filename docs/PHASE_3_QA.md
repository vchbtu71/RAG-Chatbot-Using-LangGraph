# Phase 3 QA review

## Findings and fixes

| Area | Verification and changes |
| --- | --- |
| Routing and rewrite | Verified the document, resume, web, calculator, stock, general and clarification routes. Document questions with no ready source now ask for a document. Standalone comparisons can skip rewriting. |
| Retrieval and ownership | The graph verifies ownership before reading the catalog. The existing dense and sparse filters still validate user, thread and ready document scope. The graph skips duplicate searches and preserves dense baseline mode. |
| Grounding and retries | Citation IDs have to refer to available passages. Existing bracket variants work again. Regeneration includes repair instructions, and a new draft after fresh retrieval uses both budgets. No external tool is reexecuted during answer repair. Groq rate limits end the turn with a retry-later response. |
| Provider calls | Verified Groq's JSON Schema output with the configured GPT-OSS model. Groq requests exclude private model reasoning. Tavily passages keep their source provenance. Calculator verification handles zero operands. Stock quotes validate returned symbol and price, then format the provider data directly. |
| Persistence | Existing finished SQLite history can continue under the new graph. Updated the legacy PostgreSQL import to write through the current final node. The disposable PostgreSQL test covers checkpoint persistence and rollback when import fails. |
| Deadline | Nodes reject late results. Groq, Tavily and Alpha Vantage use the remaining deadline when it is shorter than their own timeout. A synchronous Qdrant or local inference operation may finish before the deadline check regains control. |

## Live verification

| Surface | Observed result |
| --- | --- |
| Render | Health returned `200` on the longer cold start probe. Unauthenticated thread listing returned `401`. The old auth options endpoint returned `200` and guest session creation returned `403`, so the current guest workspace build could not be exercised there. |
| Vercel | Public frontend returned `200`. |
| Candidate API with live providers | Local FastAPI with isolated SQLite and embedded Qdrant returned `200` for greeting, zero-operand arithmetic, live Tavily answer with citations and a synthetic upload question with the expected code and citation. Upload returned `202`. The owner could read the saved evaluation snapshot (`200`). A second workspace received `404` for both the snapshot and the conversation. |
| Qdrant Cloud | Read-only API call succeeded using the configured connection. Candidate document indexing and retrieval were exercised against embedded Qdrant. |
| Alpha Vantage | The stock route and quote formatting passed with a provider fixture. A live key was unavailable. |

The first live web attempt hit a Groq rate limit during validation. The retry after the fix returned a cited answer. The application reports subsequent rate limits without continuing the generation loop.

## Checks run

- `python -m unittest discover -s tests -q` with `PHASE1_TEST_DATABASE_URL` pointing at a disposable local PostgreSQL 18 instance. 78 passed, with zero failures and zero skips. The service was stopped after the run.
- `node --test tests/*.test.mjs` from `frontend`. Three passed.
- `npm run build` from `frontend`. Vite production build passed.
- `ruff check --select E9,F63,F7,F82 langgraph_rag_backend.py assistant_tools.py api.py migrate_legacy.py tests`. Passed.
- `mypy --python-executable .venv/Scripts/python.exe --follow-imports=silent langgraph_rag_backend.py`. Passed for the graph module.
- `python -m compileall -q langgraph_rag_backend.py assistant_tools.py api.py migrate_legacy.py tests` and `git diff --check`. Passed.

## Manual hosted smoke check

1. After publishing the candidate to Render and Vercel, open Vercel in a fresh browser profile and confirm the personal workspace starts.
2. Send a greeting and `Calculate 87 plus 0`. Confirm the calculator path appears in the node events and returns 87.
3. Upload a synthetic text document with a unique reference code. Ask for the code and confirm the answer, source citation and evaluation snapshot.
4. Open a second isolated browser profile. Confirm it cannot access the first thread or its evaluation snapshot.
5. If the stock provider is configured, ask for an explicit ticker and confirm the quote identifies its source and any trading date returned by the provider.
