from __future__ import annotations

import os
import logging
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

from evaluation.capture import capture_for_latest_answer
from evaluation.persistence import list_answer_snapshots, save_answer_snapshot
from evaluation.routes import router as evaluation_router

from langgraph_rag_backend import (
    chatbot,
    delete_thread as delete_chat_thread,
    ingest_pdf,
    is_roman_hinglish,
    rewrite_answer_in_hinglish,
    retrieve_all_threads,
    thread_document_metadata,
)


ROOT = Path(__file__).resolve().parent
_LOGGER = logging.getLogger(__name__)
FRONTEND_DIST = ROOT / "frontend" / "dist"
RESUME_FILE = ROOT / "frontend" / "public" / "Vivek_AI_Enginner.pdf"
MAX_PDF_BYTES = 25 * 1024 * 1024

app = FastAPI(title="LangGraph RAG Chatbot", version="1.0.0")
app.include_router(evaluation_router)

frontend_origins = [
    origin.strip()
    for origin in os.getenv("FRONTEND_ORIGINS", "").split(",")
    if origin.strip()
]
frontend_origins.append("https://rag-chatbot-using-lang-graph.vercel.app")

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(dict.fromkeys(frontend_origins)),
    allow_methods=["*"],
    allow_headers=["*"],
)

if (FRONTEND_DIST / "assets").is_dir():
    app.mount(
        "/assets",
        StaticFiles(directory=FRONTEND_DIST / "assets"),
        name="assets",
    )


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000)


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type", "text") == "text"
        )
    return str(content)


def _thread_state(thread_id: str) -> list[Any]:
    state = chatbot.get_state(
        config={"configurable": {"thread_id": thread_id}}
    )
    return state.values.get("messages", [])


def _thread_summary(thread_id: str) -> dict[str, Any]:
    messages = _thread_state(thread_id)
    first_user_message = next(
        (
            _content_text(message.content)
            for message in messages
            if isinstance(message, HumanMessage)
        ),
        "New chat",
    )
    title = " ".join(first_user_message.split()) or "New chat"
    if len(title) > 48:
        title = f"{title[:47].rstrip()}…"

    return {
        "id": thread_id,
        "title": title,
        "document": thread_document_metadata(thread_id),
    }


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/resume")
def download_resume() -> FileResponse:
    if not RESUME_FILE.is_file():
        raise HTTPException(status_code=404, detail="Resume file not found.")
    return FileResponse(
        RESUME_FILE,
        media_type="application/pdf",
        filename="Vivek_AI_Enginner.pdf",
    )


@app.get("/api/threads")
def list_threads() -> list[dict[str, Any]]:
    thread_ids = retrieve_all_threads()
    summaries = [_thread_summary(thread_id) for thread_id in thread_ids]
    return [
        summary
        for summary in sorted(summaries, key=lambda row: row["title"].lower())
        if summary["title"] != "New chat"
    ]


@app.post("/api/threads")
def create_thread() -> dict[str, str]:
    return {"id": str(uuid4()), "title": "New chat"}


@app.get("/api/threads/{thread_id}")
def get_thread(thread_id: str) -> dict[str, Any]:
    messages = []
    snapshots = {
        snapshot.answer_id: snapshot
        for snapshot in list_answer_snapshots(thread_id)
    }
    for message in _thread_state(thread_id):
        if isinstance(message, HumanMessage):
            messages.append({"role": "user", "content": _content_text(message.content)})
        elif isinstance(message, AIMessage) and message.content:
            answer_id = message.id
            snapshot = snapshots.get(answer_id) if answer_id else None
            messages.append({
                "role": "assistant",
                "content": _content_text(message.content),
                "answer_id": answer_id,
                "evaluation_available": bool(snapshot and snapshot.contexts),
            })

    return {
        "id": thread_id,
        "messages": messages,
        "document": thread_document_metadata(thread_id),
    }


@app.delete("/api/threads/{thread_id}")
def delete_thread(thread_id: str) -> dict[str, bool]:
    delete_chat_thread(thread_id)
    return {"deleted": True}


@app.post("/api/threads/{thread_id}/pdf")
async def upload_pdf(thread_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please choose a PDF file.")

    contents = await file.read(MAX_PDF_BYTES + 1)
    if len(contents) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF must be 25 MB or smaller.")
    if not contents:
        raise HTTPException(status_code=400, detail="The selected PDF is empty.")

    try:
        result = await run_in_threadpool(
            ingest_pdf,
            contents,
            thread_id,
            file.filename,
        )
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not index PDF: {exc}") from exc

    return result


@app.post("/api/threads/{thread_id}/messages")
async def send_message(thread_id: str, request: ChatRequest) -> dict[str, Any]:
    message_text = request.message.strip()
    if not message_text:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    try:
        result = await run_in_threadpool(
            chatbot.invoke,
            {"messages": [HumanMessage(content=message_text)]},
            {"configurable": {"thread_id": thread_id}},
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"The assistant could not respond: {exc}") from exc

    answer_message, contexts = capture_for_latest_answer(result.get("messages", []))
    answer = (
        _content_text(answer_message.content)
        if answer_message
        else "I couldn't generate a response. Please try again."
    )
    answer_id = answer_message.id if answer_message and answer_message.id else str(uuid4())

    contains_devanagari = any("\u0900" <= character <= "\u097f" for character in answer)
    if is_roman_hinglish(message_text) and contains_devanagari:
        try:
            rewritten = await run_in_threadpool(
                rewrite_answer_in_hinglish,
                message_text,
                answer,
            )
            if rewritten and not any("\u0900" <= char <= "\u097f" for char in rewritten):
                answer = rewritten
        except Exception:
            # Keep the original answer if the optional script correction call fails.
            pass

    capture_saved = False
    if answer_message:
        try:
            save_answer_snapshot(
                answer_id=answer_id,
                conversation_id=thread_id,
                question=message_text,
                answer=answer,
                contexts=contexts,
            )
            capture_saved = True
        except Exception:
            # Do not turn a successful graph response into a chat failure if the
            # separate evaluation store is temporarily unavailable.
            _LOGGER.exception("Could not save evaluation capture for answer %s", answer_id)

    return {
        "answer": answer,
        "answer_id": answer_id,
        "evaluation_available": bool(capture_saved and contexts),
    }


@app.get("/")
def frontend() -> FileResponse:
    index_file = FRONTEND_DIST / "index.html"
    if not index_file.is_file():
        raise HTTPException(
            status_code=503,
            detail="Build the React app with `npm run build` in the frontend folder.",
        )
    return FileResponse(index_file)
