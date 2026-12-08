# LangGraph RAG Chatbot

A document question-answering chatbot with a React interface, a FastAPI service, LangGraph tools, Qdrant Cloud retrieval and inference, and Groq chat completion.

## Project layout

```text
chatbot_by_rag/
├── api.py                       # FastAPI endpoints and React static hosting
├── langgraph_rag_backend.py     # LangGraph, tools, PDF ingestion, SQLite history
├── frontend/                    # React + Vite user interface
├── chatbot.db                   # Local conversation checkpoints (created at runtime)
├── pyproject.toml
└── uv.lock
```

## Requirements

- Python 3.12+
- Node.js 20.19+ and npm
- A Groq API key
- A Qdrant Cloud URL and database API key for PDF upload and search
- A Tavily API key for web search

Create a `.env` file in this directory:

```env
GROQ_API_KEY=your_groq_api_key
QDRANT_URL=https://your-cluster.region.cloud.qdrant.io:6333
QDRANT_API_KEY=your_qdrant_database_api_key
TAVILY_API_KEY=your_tavily_api_key
```

The Alpha Vantage key is optional unless you want to use stock lookup. Qdrant
Cloud Inference must be enabled on the cluster. The app uses Qdrant's hosted
`sentence-transformers/all-MiniLM-L6-v2` model, so it does not download or run
the local PyTorch embedding model on Render.

## Install

From the project folder, install the Python dependencies:

```powershell
uv sync
```

Install the frontend dependencies:

```powershell
cd frontend
npm install
cd ..
```

## Run for development

Open two terminals in the project folder.

Terminal 1, start the API:

```powershell
uv run uvicorn api:app --reload --host 127.0.0.1 --port 8000
```

Terminal 2, start the React development server:

```powershell
cd frontend
npm run dev
```

Open the frontend URL printed by Vite, usually `http://localhost:5173`.

## Run as one local app

Build the React interface:

```powershell
cd frontend
npm run build
cd ..
```

Then start FastAPI:

```powershell
uv run uvicorn api:app --host 127.0.0.1 --port 8000
```

Open `http://localhost:8000`.

## Workflow

1. The React app sends chat, PDF upload, and conversation-history requests to FastAPI.
2. FastAPI passes chat requests to the LangGraph backend and sends PDF bytes to `ingest_pdf`.
3. PDF ingestion extracts text, splits it into chunks, and stores them in Qdrant with cloud-side embeddings scoped to that chat.
4. In a conversation with an indexed PDF, LangGraph runs the existing PDF retrieval tool once for each user turn before generating an answer. Web search, calculator, and stock lookup remain available as needed.
5. SQLite stores conversation checkpoints; FastAPI returns messages to React for display.

The PDF tool call is routed by the graph rather than left to an LLM tool-choice
decision. This keeps document context available for the answer and for the
evaluation snapshot from the same graph invocation.

Qdrant stores PDF vectors and text outside the Render process, so they remain available after a backend restart. Qdrant Cloud Inference creates query and document embeddings without loading the local PyTorch model on Render.

## API

- `GET /api/health`
- `GET /api/threads`
- `POST /api/threads`
- `GET /api/threads/{thread_id}`
- `POST /api/threads/{thread_id}/pdf`
- `POST /api/threads/{thread_id}/messages`

## RAGAS answer evaluation

The chatbot can evaluate an individual saved answer using the exact retrieved
context snapshot captured during that answer's LangGraph run. Evaluation does
not perform another search or change the chat answer. Each click creates a
separate persistent run associated with its answer and conversation.

### Metrics at a glance

| Metric | Main question it answers | Needs a reference answer? |
| --- | --- | --- |
| Faithfulness | Are the answer's claims supported by retrieved context? | No |
| Answer Relevancy | Does the answer address the user's question? | No |
| Context Precision | Are relevant retrieved chunks ranked above irrelevant ones? | Yes |
| Context Recall | Does retrieved context contain the information in the reference? | Yes |
| Answer Correctness | Does the answer agree with the trusted reference? | Yes |

If no reference is supplied, the last three metrics are marked unavailable
with a null score; they are not assigned zero. The chatbot answer is never
used as its own reference. Overall score is shown only when all five metrics
have numeric results.

### Reading the implementation

Start with [`evaluation/README.md`](evaluation/README.md) for the complete
step-by-step explanation and input fields for each metric. The implementation
is divided by responsibility:

1. [`evaluation/evaluation_metrics.py`](evaluation/evaluation_metrics.py) -
   names the metrics and maps them to RAGAS implementations.
2. [`evaluation/evaluation_service.py`](evaluation/evaluation_service.py) -
   loads the saved answer snapshot, builds metric inputs, handles unavailable
   and failed metrics, and coordinates a run.
3. [`evaluation/ragas_evaluator.py`](evaluation/ragas_evaluator.py) -
   configures the evaluator-only Groq LLM and embeddings, then calculates
   individual scores.
4. [`evaluation/persistence.py`](evaluation/persistence.py) - stores run
   statuses and results so history survives refreshes and, with a persistent
   database path, backend restarts.
5. [`evaluation/routes.py`](evaluation/routes.py) - provides the evaluation
   API used by the frontend.

For live scoring, set `RAGAS_GROQ_API_KEY` or reuse `GROQ_API_KEY`. Optional
settings are `RAGAS_GROQ_MODEL`, `RAGAS_EMBEDDING_MODEL`,
`RAGAS_GROQ_BASE_URL`, and `RAGAS_GROQ_TEMPERATURE`. The evaluator uses local
FastEmbed embeddings and does not replace the chatbot's configured models.

## Deploy frontend and backend

The backend is configured as a Render Blueprint in `render.yaml`. Push this
project to GitHub, then create a Blueprint in Render from the repository. If
`RAG_Chatbot` is the repository root, leave Render's Root Directory blank. If
the project is a subfolder in the repository, set Root Directory to
`RAG_Chatbot`.

When Render prompts for Blueprint environment values, set:

- `GROQ_API_KEY`: your Groq API key.
- `QDRANT_URL`: the database URL for your Qdrant Cloud cluster.
- `QDRANT_API_KEY`: a database access key for that cluster (not a Cloud Management key).
- `TAVILY_API_KEY`: your Tavily key for web search.
- `FRONTEND_ORIGINS`: the exact Vercel origin, for example
  `https://your-project.vercel.app` (no trailing slash). You can fill this in
  after the first Vercel deployment and redeploy the backend.
- `ALPHA_VANTAGE_API_KEY`: optional; add it in Render if you use stock lookup.

Render uses the health check at `/api/health`. The service start and build
commands are defined in `render.yaml` and use the committed `uv.lock` file. Enable
Cloud Inference for the Qdrant cluster; the code uses Qdrant's hosted
`sentence-transformers/all-MiniLM-L6-v2` model.

For Vercel, import the same repository and set the project Root Directory to
`frontend` (or `RAG_Chatbot/frontend` if the repository contains this project
as a subfolder). The included `frontend/vercel.json` sets the build command and
output folder. Add this Vercel environment variable, replacing the example
with your Render service URL and omitting the trailing slash:

```env
VITE_API_URL=https://your-api.onrender.com
```

Redeploy Vercel after adding or changing this variable. The API key belongs
only in Render; never put it in a `VITE_` variable. For local frontend
development, leave `VITE_API_URL` unset so Vite uses its `/api` proxy.

The conversation database is SQLite on Render's local filesystem, which is
ephemeral by default. Attach a persistent disk and configure the database path
before relying on conversation history across service restarts. Evaluation
snapshots, runs, and results use a separate SQLite database at
`evaluation.db` by default; its filesystem is ephemeral by default too. Set
`EVALUATION_DB_PATH` to a path on the attached persistent disk (for example,
`/var/data/evaluation.db`) to keep evaluation history across backend restarts.
Uploaded PDF vectors are stored in Qdrant and survive backend restarts.
