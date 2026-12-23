"""Content-free LangSmith telemetry; bounded asynchronous export never gates chat."""
import hashlib
import json
import logging
import os
import queue
import threading
from datetime import datetime, timezone
from uuid import uuid4
from langchain_core.callbacks import BaseCallbackHandler

LOG = logging.getLogger(__name__)
if not LOG.handlers:
    LOG.addHandler(logging.StreamHandler())
LOG.setLevel(logging.INFO)
LOG.propagate = False
_QUEUE = queue.Queue(maxsize=512)
_LOCK = threading.Lock()
_WORKER = None
_COUNTERS = {"exported": 0, "export_errors": 0, "dropped": 0}
NODES = set("classify_intent rewrite_query hybrid_retrieve rerank_documents grade_context execute_web_search execute_calculator execute_stock_lookup generate_answer verify_grounding finalize_response request_clarification abstain_response".split())
SAFE = set("failed duration_ms parse_ms chunk_ms dense_prepare_ms sparse_embed_ms qdrant_upsert_ms chunk_count embedding_batches embedding_provider selected_route intent ready_document_count requested_document_count document_scope_explicit authorized_document_count retrieval_retry_count generation_retry_count retrieved_chunks retrieval_dense retrieval_sparse retrieval_rrf retrieval_candidates retrieval_fallback retrieval_passage_rows retrieval_reranked retrieval_context_candidates retrieval_context_accepted model input_tokens output_tokens cost_usd termination_status request_id conversation_ref answer_ref generation_trace_id metric_count evaluation_status".split())

def safe_metadata(values):
    return {key: value for key, value in values.items() if key in SAFE and
            isinstance(value, (str, int, float, bool, type(None))) and
            (not isinstance(value, str) or len(value) <= 128)}

def opaque(value):
    return hashlib.sha256(str(value).encode()).hexdigest()[:24]

def operational(event, **values):
    LOG.info(json.dumps({"event": event, **safe_metadata(values)}, allow_nan=False))

def export_error_details(exc):
    """Return only non-sensitive failure diagnostics from an SDK exception chain."""
    cause = exc
    status = None
    for _ in range(4):
        response = getattr(cause, "response", None)
        code = getattr(response, "status_code", None)
        if isinstance(code, int) and 100 <= code <= 599:
            status = code
            break
        cause = getattr(cause, "__cause__", None) or getattr(cause, "__context__", None)
        if cause is None:
            break
    return {"error_type": type(exc).__name__,
            "cause_type": type(cause).__name__ if cause else None,
            "http_status": status}

def _silence_sdk_logging():
    # The SDK logs full feedback exceptions before re-raising. Its response
    # body may include private data; retain only our sanitized failure record.
    logging.getLogger("langsmith.client").disabled = True

def _worker():
    from langsmith import Client
    _silence_sdk_logging()
    client = None
    while True:
        method, payload = _QUEUE.get()
        try:
            if client is None:
                client = Client(api_key=os.environ["LANGSMITH_API_KEY"].strip(),
                    api_url=os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com"),
                    auto_batch_tracing=False, timeout_ms=2000)
            getattr(client, method)(**payload)
            _COUNTERS["exported"] += 1
        except Exception as exc:
            _COUNTERS["export_errors"] += 1
            # Exception text may contain request headers or private data.
            LOG.warning(json.dumps({"event": "trace_export_failed", **export_error_details(exc)}))
        finally:
            _QUEUE.task_done()

def export(method, **payload):
    global _WORKER
    if os.getenv("LANGSMITH_TRACING", "false").lower() != "true" or not os.getenv("LANGSMITH_API_KEY"):
        return
    try:
        with _LOCK:
            if _WORKER is None or not _WORKER.is_alive():
                _WORKER = threading.Thread(target=_worker, daemon=True, name="safe-trace-export")
                _WORKER.start()
        _QUEUE.put_nowait((method, payload))
    except Exception:
        _COUNTERS["dropped"] += 1

def metrics():
    return {**_COUNTERS, "queued": _QUEUE.qsize()}

class ExecutionTrace(BaseCallbackHandler):
    """LangChain callback plus explicit LangGraph node events. No raw I/O is exported."""
    raise_error = False
    def __init__(self, request_id, thread):
        self.run_id = str(uuid4())
        self.metadata = {"request_id": request_id, "conversation_ref": opaque(thread)}
        self.nodes = {}
        self.active_node = None
        self.start(self.run_id, "agent_execution", "chain", None, self.metadata)

    def start(self, run_id, name, run_type, parent, metadata=None):
        export("create_run", id=str(run_id), name=name, run_type=run_type,
               inputs={}, parent_run_id=parent, start_time=datetime.now(timezone.utc),
               project_name=os.getenv("LANGSMITH_PROJECT", "contextiq"),
               extra={"metadata": safe_metadata(metadata or {})})

    def end(self, run_id, metadata=None, failed=False):
        export("update_run", run_id=str(run_id), end_time=datetime.now(timezone.utc),
               outputs=safe_metadata(metadata or {}), error="execution_failed" if failed else None)

    def node(self, value):
        name = value.get("node")
        if name not in NODES:
            return
        if value.get("status") == "started":
            span = str(uuid4())
            self.nodes[name] = span
            self.active_node = span
            self.start(span, name, "tool" if name.startswith("execute_") else "chain", self.run_id)
        elif name in self.nodes:
            self.end(self.nodes.pop(name), value, value.get("status") == "failed" or bool(value.get("failed")))
            self.active_node = None

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        self.start(run_id, "llm_call", "llm", self.active_node or self.run_id)

    def on_llm_end(self, response, *, run_id, **kwargs):
        usage = (response.llm_output or {}).get("token_usage", {})
        self.end(run_id, {"input_tokens": usage.get("prompt_tokens"),
                          "output_tokens": usage.get("completion_tokens")})

    def on_llm_error(self, error, *, run_id, **kwargs):
        self.end(run_id, failed=True)

    def finish(self, result=None, **values):
        result = result or {}
        counts = result.get("retrieval_counts") or {}
        retrieval_fields = {
            "retrieval_dense": "dense", "retrieval_sparse": "sparse",
            "retrieval_rrf": "rrf", "retrieval_candidates": "candidates",
            "retrieval_fallback": "text_fallback", "retrieval_reranked": "reranked",
            "retrieval_passage_rows": "passage_rows",
            "retrieval_context_candidates": "context_candidates",
            "retrieval_context_accepted": "context_accepted",
        }
        metadata = safe_metadata({**self.metadata, "generation_trace_id": self.run_id, **values,
            "selected_route": result.get("selected_route"),
            "ready_document_count": result.get("ready_document_count"),
            "requested_document_count": result.get("requested_document_count"),
            "document_scope_explicit": result.get("document_scope_explicit"),
            "authorized_document_count": len(result.get("authorized_document_scope", [])),
            "retrieval_retry_count": result.get("retrieval_retry_count", 0),
            "generation_retry_count": result.get("generation_retry_count", 0),
            "retrieved_chunks": len(result.get("evidence", [])),
            **{field: counts[key] for field, key in retrieval_fields.items()
               if isinstance(counts.get(key), (int, float))},
            "termination_status": result.get("termination_status", "failed")})
        self.end(self.run_id, metadata, bool(result.get("error_status")) or not result)
        operational("graph_execution", **metadata)


def private_evaluation(fn):
    """Keep judge inputs and private contexts out of automatic SDK traces."""
    from functools import wraps
    @wraps(fn)
    async def wrapped(*args, **kwargs):
        from langsmith import tracing_context
        with tracing_context(enabled=False):
            return await fn(*args, **kwargs)
    return wrapped
