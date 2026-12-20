# OCR and failed document recovery

## Tesseract configuration

Image files and scanned PDF pages use the existing Tesseract OCR path in `document_index.py`. OCR is not silently skipped: ingestion fails if Tesseract cannot start, its configured language data is missing, OCR times out, or extraction fails.

Configuration:

| Variable | Default | Purpose |
| --- | --- | --- |
| `TESSERACT_CMD` | `tesseract` found on `PATH` | Optional executable name or absolute path (`tesseract.exe` on Windows). |
| `TESSDATA_PREFIX` | Tesseract's normal discovery | Optional directory containing the trained language data. |
| `TESSERACT_LANG` | `eng` | Tesseract language code(s), for example `eng` or `eng+spa`. Each requested language is checked before OCR. |
| `DOCUMENT_RETRY_RETENTION_DAYS` | `7` | Number of days (clamped to 1–90) to retain the original of a failed document for retry. |

Example local Windows values (adjust for the installed version/location):

```dotenv
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
TESSDATA_PREFIX=C:\Program Files\Tesseract-OCR\tessdata
TESSERACT_LANG=eng
```

On Linux, a typical system package installation exposes `/usr/bin/tesseract`; use the path and trained-data directory supplied by that environment. API background tasks and Celery tasks both execute `document_index.ocr` in their worker process, so the executable and `TESSDATA_PREFIX` must be configured in every process that runs ingestion.

The current local Windows environment was checked with PowerShell `Get-Command tesseract`; no executable was installed. The OCR code's explicit configured-path resolution is covered by mocked Windows-path tests, not by a live Tesseract binary. Render's native runtime does not include Tesseract or language data. Render's official runtime documentation lists the supported native utilities and directs projects needing an unlisted OS tool to a different runtime setup ([Render native runtimes](https://render.com/docs/native-runtimes)); the current project does not use Docker, and no supported native Tesseract provisioning is configured. Therefore hosted image/scanned-PDF OCR remains unavailable until Render supplies Tesseract and the requested trained data through an approved runtime setup. Merely setting `TESSERACT_CMD` to a nonexistent path will not enable it.

## Retry and re-upload behavior

- A failed document with its original file still stored can be retried at `POST /api/threads/{thread_id}/documents/{doc_id}/retry`.
- A missing document remains a `404`. A document in a non-failed state returns `409`. A failed document without its original returns `409` with an instruction to re-upload.
- `POST /api/threads/{thread_id}/documents/{doc_id}/reupload` accepts a replacement file only for an owner-scoped failed document whose original is missing. It replaces the stored original on the existing document ID, returns `202`, and queues indexing. It does not insert a second document row.
- Existing indexing cleanup removes stale Qdrant vectors and passage rows before a new attempt, and removes partial records if indexing fails.
- Failed-document originals are retained in the existing private database row for `DOCUMENT_RETRY_RETENTION_DAYS` (default 7 days, bounded to 1–90). Expiration is applied when that conversation's document list is fetched or a retry is attempted, so expired bytes can remain in storage until the next such request. Ready originals remain attached to their document for existing private PDF preview behavior and are removed when the document is deleted. No new temporary or public file storage is introduced.

## Verification status

The targeted run `uv run python -m pytest -q -p no:cacheprovider tests/test_document_ocr.py tests/test_workspace_api.py` passed **27 tests, 0 failures**, with one dependency deprecation warning. The full backend run `uv run python -m pytest -q -rs -p no:cacheprovider` passed **139 tests, 0 failures, 1 PostgreSQL-dependent skip**, with three warnings. Frontend `npm.cmd test` passed **11 tests** (8 mocked React component tests and 3 Node tests); `npm.cmd run build` passed in 1.07 seconds. `git diff --check` passed. Deterministic tests exercise PNG and JPEG parser routing, scanned PDF OCR routing, ordinary text-PDF extraction without OCR, configured executable and language discovery, missing executable/language errors, retry with a retained original, successful retry state transition, missing-original re-upload, ownership checks and reuse of the same document ID. OCR parser tests mock the OCR subprocess; no live image recognition or hosted Render OCR was verified because Tesseract is absent from the local Windows host and Render native runtime.
