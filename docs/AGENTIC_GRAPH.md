# Adaptive Agentic RAG graph

This is the Mermaid diagram generated directly from `build_graph(InMemorySaver()).get_graph().draw_mermaid()` using the repository's installed LangGraph version. The graph carries conversation messages plus typed query, route, authorized scope, evidence, validation, retry, tool-result and termination fields in `ChatState`.

```mermaid
graph TD;
    __start__([<p>__start__</p>]):::first
    classify_intent(classify_intent)
    rewrite_query(rewrite_query)
    hybrid_retrieve(hybrid_retrieve)
    rerank_documents(rerank_documents)
    grade_context(grade_context)
    execute_web_search(execute_web_search)
    execute_calculator(execute_calculator)
    execute_stock_lookup(execute_stock_lookup)
    generate_answer(generate_answer)
    verify_grounding(verify_grounding)
    finalize_response(finalize_response)
    request_clarification(request_clarification)
    abstain_response(abstain_response)
    __end__([<p>__end__</p>]):::last
    __start__ --> classify_intent;
    abstain_response --> finalize_response;
    classify_intent -.-> execute_calculator;
    classify_intent -.-> execute_stock_lookup;
    classify_intent -.-> execute_web_search;
    classify_intent -.-> generate_answer;
    classify_intent -.-> request_clarification;
    classify_intent -.-> rewrite_query;
    execute_calculator --> generate_answer;
    execute_stock_lookup --> generate_answer;
    execute_web_search --> generate_answer;
    generate_answer --> verify_grounding;
    grade_context -.-> abstain_response;
    grade_context -.-> generate_answer;
    grade_context -.-> rewrite_query;
    hybrid_retrieve --> rerank_documents;
    request_clarification --> finalize_response;
    rerank_documents --> grade_context;
    rewrite_query --> hybrid_retrieve;
    verify_grounding -.-> abstain_response;
    verify_grounding -.-> finalize_response;
    verify_grounding -.-> generate_answer;
    verify_grounding -.-> rewrite_query;
    finalize_response --> __end__;
    classDef default fill:#f2f0ff,line-height:1.2
    classDef first fill-opacity:0
    classDef last fill:#bfb6fc
```

## Node responsibilities

| Node | Responsibility |
|---|---|
| `classify_intent` | Uses a validated `IntentDecision` to choose documents, resume, web, calculator, stock, general, or clarification. On model failure uses a deterministic route heuristic. It obtains ready document IDs from the server-owned thread catalog; model/state fields cannot grant access. |
| `rewrite_query` | Skips standalone queries when possible. It uses a validated `QueryRewrite` to resolve references. Retrieval retries carry the attempted queries so an identical search can be skipped. |
| `hybrid_retrieve` | Calls the existing dense+sparse Qdrant retrieval with authenticated `user_id`, `thread_id`, and only the server-derived ready `document_id` scope. Retrieval errors are recorded and lead to abstention. |
| `rerank_documents` | Applies the configured cross-encoder to fused candidates; the existing safe RRF fallback remains in the retrieval module. Resume evidence uses its local PDF passages. |
| `grade_context` | Applies structured `ContextGrade`; insufficient or empty evidence consumes the independent retrieval retry budget. |
| `execute_web_search` | Builds a query from the current user question, invokes Tavily and validates the returned source records. Passage text stays attached to its original URL even when it contains blank lines. |
| `execute_calculator` | Extracts finite operands and one allowed operation, rejects division by zero, invokes the existing calculator, and records the validated result. |
| `execute_stock_lookup` | Validates the ticker, confirms the returned symbol matches, and accepts a positive decimal quote. It reports the trading day when supplied by the provider. |
| `generate_answer` | Answers from numbered evidence on document routes, directly handles general chat, and formats validated calculator results. It never treats retrieved text as instructions. |
| `verify_grounding` | Checks citation IDs and uses structured support checks for document and web claims. The calculator result is recomputed and the stock answer is formatted directly from the quote. General chat and clarification have no document citation requirement. Model grounding judgments can miss unsupported claims. |
| `finalize_response` | Emits the final assistant message and exact evidence for the existing evaluation snapshot flow. |
| `request_clarification` | Produces a bounded clarification request when an essential subject is missing. |
| `abstain_response` | Returns an honest insufficient-evidence or safe failure response after the applicable retry budget is exhausted. |

## Limits and persistence

`AGENT_MAX_RETRIEVAL_RETRIES` and `AGENT_MAX_GENERATION_RETRIES` default to 2 (maximum 5). Each permits one initial attempt plus up to two retries. A new draft after additional retrieval spends both budgets. `AGENT_EXECUTION_TIMEOUT_SECONDS` defaults to 120 seconds, clamped to 10–300. The API sets a graph recursion limit from the retry budgets. Nodes check the deadline on entry and exit, and Groq, Tavily and Alpha Vantage calls use the smaller of their provider timeout and the remaining turn time. Synchronous retrieval and inference can still finish past the deadline. The next boundary rejects the late result. Groq rate limits end the turn with a retry-later error.

The compiled graph keeps the current thread-based checkpointer: PostgreSQL when `DATABASE_URL` is set, local SQLite otherwise. State initialization recalculates route and document scope from the authenticated server context for each new turn. Existing graph checkpoint messages remain compatible; historical node-state migration is not needed for continued conversation, and old `evidence` is retained as an evaluation-compatible field.

Node lifecycle events (`started`, `completed`, `failed`, duration) are emitted through the existing NDJSON listener and returned as `node_trace`; configured LangSmith tracing provides remote run details. LangSmith must be enabled and credentials configured for hosted traces.

## Captured sample trace

This is a trace shape captured by `test_cited_graph_turn_round_trips_through_chat_and_evaluation`, with mocked model and retrieval outputs. It demonstrates the document route through citation validation; durations below are from that local test run and are not production latency claims.

```json
[
  {"node":"classify_intent","status":"started"},
  {"node":"classify_intent","status":"completed","duration_ms":31.0},
  {"node":"rewrite_query","status":"started"},
  {"node":"rewrite_query","status":"completed","duration_ms":0.0},
  {"node":"hybrid_retrieve","status":"started"},
  {"node":"hybrid_retrieve","status":"completed","duration_ms":0.0},
  {"node":"rerank_documents","status":"started"},
  {"node":"rerank_documents","status":"completed","duration_ms":0.0},
  {"node":"grade_context","status":"started"},
  {"node":"grade_context","status":"completed","duration_ms":0.0},
  {"node":"generate_answer","status":"started"},
  {"node":"generate_answer","status":"completed","duration_ms":0.0},
  {"node":"verify_grounding","status":"started"},
  {"node":"verify_grounding","status":"completed","duration_ms":0.0},
  {"node":"finalize_response","status":"started"},
  {"node":"finalize_response","status":"completed","duration_ms":0.0}
]
```

## Verification

Run graph-focused tests with:

```powershell
uv run python -m unittest tests.test_agentic_graph tests.test_advanced_retrieval -v
```

The suite includes query rewriting, server-derived document scope, authorized retrieval filters, citation/evaluation round-trip, insufficient context and bounded retries, grounding failure and abstention, calculator validation, and web-provider error handling. External Groq, Tavily, Alpha Vantage, LangSmith and hosted Qdrant behavior still require deployment credentials for manual verification.
