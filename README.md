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
4. LangGraph selects PDF retrieval, web search, calculator, or stock lookup as needed.
5. SQLite stores conversation checkpoints; FastAPI returns messages to React for display.

Qdrant stores PDF vectors and text outside the Render process, so they remain available after a backend restart. Qdrant Cloud Inference creates query and document embeddings without loading the local PyTorch model on Render.

## API

- `GET /api/health`
- `GET /api/threads`
- `POST /api/threads`
- `GET /api/threads/{thread_id}`
- `POST /api/threads/{thread_id}/pdf`
- `POST /api/threads/{thread_id}/messages`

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
before relying on conversation history across service restarts. Uploaded PDF
vectors are stored in Qdrant and survive backend restarts.
