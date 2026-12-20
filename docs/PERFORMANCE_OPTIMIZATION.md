# Performance measurements and readiness

## Local dense embedding benchmark (provided execution)

Configuration: local dense embedding provider, 100 text samples per run, five repetitions per batch size, forward and reverse execution orders. Results below were supplied from a successful local benchmark run; they are not measurements produced in this documentation update.

| Batch size | Forward median (s) | Reverse median (s) | Average of medians (s) |
|---:|---:|---:|---:|
| 1 | 0.972741 | 0.911374 | 0.942058 |
| 2 | 1.284187 | 0.727132 | 1.005660 |
| 4 | 1.250246 | 0.653120 | 0.951683 |
| 8 | 1.100028 | 0.575119 | 0.837574 |
| 16 | 1.226442 | 0.587456 | 0.906949 |

Batch size 8 has the lowest average of the two median latencies, approximately 11.1% below batch size 1. Reverse-order batch size 8 throughput was 173.88 texts/second. Forward and reverse results differ significantly, so these runs do not establish a reliable production speedup. Python-traced memory is not total process RAM. Local dense embedding results do not establish Qdrant Cloud inference or full PDF ingestion performance. Production low-memory batch size remains 1.

Reproduce the benchmark with:

```powershell
uv run python -m docs.benchmark_embeddings --runs 5 --count 100 --sizes "1,2,4,8,16"
```

## Readiness endpoint

`GET /api/health` remains a lightweight liveness response: `200 {"status":"ok"}`. `GET /api/ready` checks the configured database with `SELECT 1`, and checks Qdrant metadata only when `QDRANT_URL` is configured. It reuses the cached Qdrant client and does not load models, perform embeddings, or call an LLM. Redis, Groq, OCR executables, and optional local Qdrant are not readiness dependencies. Success returns HTTP 200 with `{"status":"ready","checks":...}`; required dependency failure returns HTTP 503 with status `unavailable`. Responses disclose dependency state only, never addresses or credentials. The current frontend opens the workspace directly and does not display a full-screen wake-up gate; backend errors use the existing workspace error state.


## Readiness contract

GET /api/health remains HTTP 200 with {"status":"ok"} regardless of dependency state. GET /api/ready returns HTTP 503 with {"status":"initializing","checks":{}} until application lifespan initialization completes. After initialization it checks the configured database and, when QDRANT_URL is nonempty, Qdrant metadata. Success: HTTP 200 {"status":"ready","checks":{"database":"ready","qdrant":"ready"}} (or qdrant optional without QDRANT_URL). Dependency failure or the 2.5 second aggregate probe deadline returns HTTP 503 {"status":"unavailable","checks":{...}}; check values are eady, unavailable, optional, or 	imeout. Client polling should distinguish initializing from unavailable and retry with bounded backoff. Responses expose no endpoint, credential, or exception detail.
