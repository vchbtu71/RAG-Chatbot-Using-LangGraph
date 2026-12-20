# LangSmith execution observability

This integration uses installed LangSmith 0.16.9 and the public Client.create_run/update_run/create_feedback APIs with a LangChain BaseCallbackHandler. Each authorized chat has a generated graph run UUID, server-generated request UUID, and hashed conversation reference. The callback attaches LLM spans to explicit LangGraph node spans. Retrieval, reranking, grading, grounding, external tools and retries appear as individual node executions. This records factual execution events, never model reasoning.

## Configuration

Set LANGSMITH_TRACING=true, LANGSMITH_API_KEY to a key authorized for the intended LangSmith workspace, LANGSMITH_PROJECT=contextiq and optionally LANGSMITH_ENDPOINT=https://api.smith.langchain.com in Render environment settings. If using an organization-scoped key, set LANGSMITH_WORKSPACE_ID to the intended workspace ID. Keep secrets out of Git. Save and deploy manually. Set LANGSMITH_TRACING=false to disable external export; normal chat and local telemetry remain available. No Docker or deployment automation is required.

The app deliberately disables automatic content-bearing tracing around graph and evaluation executions. The custom callback sends empty inputs and allowlisted operational outputs only. Prompts, answers, document passages, filenames, raw tool responses, user IDs, tokens, credentials and exception messages are excluded. Original conversation IDs are hashed. Disabling LANGSMITH_HIDE_INPUTS/HIDE_OUTPUTS does not enable content export in this implementation. Other scripts using LangSmith independently must configure their own privacy controls.

## Recorded telemetry

Root spans contain model, duration from span timestamps, aggregated input/output tokens when supplied by the provider, optional cost from MODEL_PRICES_JSON, selected route, retrieved count, separate retrieval/generation retry counters and terminal status. Node spans have elapsed milliseconds and sanitized failure flags. LLM spans contain token counts when llm_output.token_usage is supplied; root usage remains available from the existing usage callback when streaming responses omit per-call totals. Null usage/cost means unavailable, not zero. Tools that return a safe error are marked failed even if the Python call returned normally.

Generation run IDs are associated with answer IDs and authorized conversations in the existing evaluation SQLite database. RAGAS completed numeric metrics become feedback attached to the generation trace. Raw judge prompts, contexts, reference answers and explanations are not exported. Existing evaluation-store persistence limitations also apply to this correlation mapping. Conversation deletion removes the local mapping; it does not erase already exported LangSmith traces. Configure trace retention in LangSmith for your requirements.

The exporter uses a bounded 512-operation queue and one daemon worker, with a two-second SDK network timeout. Exceptions and queue overflow are swallowed; safe export failure logs are emitted and counters are available through observability.metrics() for operator diagnostics. The worker disables LangSmith SDK logging because its feedback failure handler logs full exception tracebacks and provider response bodies; only the application's sanitized error class and HTTP status are retained. These process counters reset on restart. Trace export is best effort: queue saturation, shutdown or network failure can leave partial/missing traces and feedback. There is no durable trace delivery guarantee.

JSON application logs include graph metrics and HTTP request durations with correlation UUIDs. X-Request-ID is returned and exposed through CORS. Request URLs, headers and bodies are omitted. Existing per-conversation analytics continue storing usage and latency. Do not log request bodies or enable provider debug logs in production.

## Frontend

During streaming, expand Agent activity below the partial answer to see actual node starts, completions, failures and elapsed milliseconds. It is optional and collapsed initially. It contains no chain-of-thought and no raw tool responses.

## Verification

Local commands: `.venv/Scripts/python.exe -m unittest discover -s tests`, `npm --prefix frontend run build`, and Python compilation of changed backend modules. Callback tests capture exported operations without network calls and verify parent relationships, successful termination, tool failures, retries, disabled export, redaction and non-blocking enqueue errors. These are synthetic tests, not proof of hosted ingestion.

Manual hosted check:
1. Configure a valid LangSmith key and project; manually redeploy Render.
2. Upload a small PDF and ask an evidence-based question. Expand Agent activity; check node events and the response's generation_trace_id.
3. Open that run in LangSmith. Check root -> nodes -> LLM nesting, timings, route and chunk counts; verify no prompt, document, answer or credential text appears.
4. Evaluate the answer and check metric feedback on the same run.
5. Cause a web-tool failure in a development environment; inspect sanitized failure and bounded retries.
6. Set LANGSMITH_TRACING=false and verify chat/upload/evaluation still work with no new traces. Repeat with an invalid key: chat should still finish while trace_export_failed is logged.

If `trace_export_failed` reports HTTP 403, LangSmith rejected the configured credential or workspace permissions. Verify the key was created in the LangSmith organization/workspace you are inspecting, and that the endpoint region and optional workspace ID match. Replace the Render secret with a newly generated key for that workspace if necessary, redeploy, and then rerun steps 2–4. Do not paste the key into logs, chat, Git, or screenshots. HTTP 403 is not proof that the SDK successfully stored any trace; a returned `generation_trace_id` is only the local correlation ID until the run is visible in LangSmith. Export failure logs include only exception class and HTTP status, never the error body.

No LangSmith key is configured locally. Live LangSmith ingestion and feedback remain unverified until the 403 response is resolved and the runs are visible in LangSmith.

## Example shape (illustrative, not a hosted trace)

agent_execution [request_id, conversation_ref, selected_route=documents]
  classify_intent [duration_ms]
    llm_call [input_tokens, output_tokens]
  rewrite_query
  hybrid_retrieve [retrieved_chunks]
  rerank_documents
  grade_context
  generate_answer
    llm_call
  verify_grounding
  finalize_response

Retries create additional spans rather than overwriting earlier attempts.

## Recorded local verification

Initial full suite: 108 tests, OK, 1 skipped. After evaluation privacy-wrapper changes, the 27 evaluation tests passed. Observability tests cover safe HTTP diagnostics and SDK log suppression; Python compilation and `git diff --check` passed. Frontend production build passed in the initial implementation. The earlier full RAG benchmark and human-review limitations remain pending.

Hosted verification on December 20, 2026: Render deployment `8dc4a7a` succeeded. `/api/health` returned 200. A synthetic calculator chat returned 200, answer `42`, 10 execution events, and correlation ID `781b529b-f33a-4655-b60b-97edca8ed220`. Its asynchronous evaluation returned 202, then completed with Answer Relevancy `0.8781137818314394` and Answer Correctness `0.8877427514674749`; the three document-context metrics were unavailable for a calculator answer. These are one-example diagnostic scores, not benchmark results. Render logs showed HTTP 403 for both run and feedback exports, so no hosted LangSmith trace or feedback was verified. The LangSmith UI under the inspected Personal organization showed no new trace. The configured Render key value was not inspected or exposed. A previous synthetic one-page PDF chat on the earlier deployment returned 200 with citation `[1]`, but its evaluation poll encountered HTTP 502; that document-specific evaluation was not repeated after this deployment.



## Phase 6 completion record

Phase 6 is implementation-complete for the current project scope. The retained ExecutionTrace, bounded asynchronous export queue, privacy safeguards, generation/evaluation linking, and factual frontend activity events are covered by the local observability suite: 7 passed. Hosted LangSmith trace verification remains pending because previous export attempts returned HTTP 403. Do not treat local correlation IDs as proof of hosted trace ingestion.
