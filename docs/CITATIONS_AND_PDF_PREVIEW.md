# Evidence citations and PDF preview

## How a citation maps to evidence

Each ingested document receives a UUID. Each split passage receives a repeatable UUID derived from that document UUID and the passage's stable ingestion offset. PDF passages retain the source filename, original 1-based page, chunk text, and the nearest PDF outline section when the file contains a table of contents. Retrieval and reranking carry these fields forward unchanged.

The answer prompt numbers the retrieved evidence in order. Answer generation uses a validated structured schema containing both answer text and its citation ID list. The graph checks that these IDs match the inline `[n]` markers and refer to items in that retrieved evidence list; the final response attaches the same integer as `metadata.citation_id`. Answer snapshots persist the answer and exact retrieved passages with their metadata. Conversation history reloads those snapshots, so source cards and citations remain available after a page refresh.

The citation check confirms reference integrity and asks the model to judge whether claims are supported. It is a useful review signal, not a guarantee that every factual claim is correct.

## Private source routes

All routes below are nested under the authenticated, owner-checked conversation route:

- `GET /api/threads/{thread_id}/answers/{answer_id}/sources/{citation_id}` returns the saved excerpt and its document, chunk, page, and section identifiers. The source ID must exist in that answer snapshot. The source document must still belong to that conversation.
- `GET /api/threads/{thread_id}/documents/{document_id}/file` returns the retained original PDF as a private `application/pdf` response. The endpoint checks the conversation and document IDs together and disables caching.
- `GET /api/threads/{thread_id}/documents/{document_id}/preview?page={page}` remains available for a rendered PNG of one original page.

The frontend sends its bearer token to fetch the original PDF, creates an in-memory browser object URL, and opens the cited page in the browser's PDF viewer. It does not create a public or permanent file URL. The object URL is revoked when the viewer closes or its source changes. If a document has been deleted, the old answer still shows its saved excerpt; the app explains that the original file can no longer be opened.

PDF uploads are checked for the PDF file signature, default to a 100 MiB upload cap (`MAX_PDF_SIZE_MB`), and retain the 500-page processing limit. PNG/JPEG/WebP uploads default to 10 MiB (`MAX_IMAGE_SIZE_MB`) and retain the OCR pixel guard. React renders source text as text, not injected HTML. PDF sections are populated from document outlines; files without outlines have no section label. The upload cap is not a guarantee that a memory-constrained hosted worker can complete indexing of a very large PDF.

Original uploaded files are stored in the existing PostgreSQL `docs.original` column. On hosted use, set `DATABASE_URL` to a managed persistent PostgreSQL database. Local SQLite files and vector-store files are development storage and may not survive an ephemeral deployment. Qdrant stores passage text and vectors, not the original PDF preview file.

## Demonstration

Upload [citation-demo.pdf](assets/citation-demo.pdf), then ask:

> Compare the reported revenue in fiscal 2024 and fiscal 2025, and calculate the growth from 2024 to 2025.

The two page sections contain $120 million and $138 million. A grounded answer should cite the source passage on page 1 for fiscal 2024 and page 2 for fiscal 2025. Select each `[n]` marker to expand its source card, then choose **Open PDF at page 1** or **Open PDF at page 2**. These are demonstration inputs, not an evaluation score or a claim about model accuracy.

Run the page/citation authorization tests with:

```powershell
\.venv\Scripts\python.exe -m unittest tests.test_workspace_api.WorkspaceApiTests.test_private_pdf_file_and_citation_excerpt_use_original_pages_and_owner tests.test_advanced_retrieval.AdvancedRetrievalTests.test_pdf_outline_sections_and_original_page_numbers_reach_qdrant -v
```
