from __future__ import annotations

import hmac
import asyncio
import ipaddress
import json
import logging
import math
import os
import queue
import re
import secrets
import sqlite3
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4

import requests
from dotenv import load_dotenv
load_dotenv()

from fastapi import APIRouter, BackgroundTasks, Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from pydantic import BaseModel, Field
from psycopg.errors import UniqueViolation

from document_index import (DENSE, SUFFIXES, VECTOR_VERSION, index_document,
                            low_memory_embedding, recover_interrupted_indexes, remove_vectors,
                            upload_limit_bytes)
from evaluation import persistence as evaluations
from evaluation.routes import router as evaluation_router
from evaluation.schemas import RetrievedContext
from groq import RateLimitError
from langgraph_rag_backend import MODELS, RESUME, agent_config, chatbot
from workspace import (check_owner, db, doc_list, initialize, limit, own_thread, password_hash,
                       expire_failed_originals, principal, revoke_session, rows, thread_lease, token, thread_owner)

from observability import ExecutionTrace, operational
from langsmith import tracing_context

LOG = logging.getLogger(__name__)
DIST = Path(__file__).parent / "frontend/dist"
_readiness_state = "initializing"
_readiness_lock = threading.Lock()
_readiness_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="readiness")
_readiness_future = None


@asynccontextmanager
async def lifespan(app):
    global _readiness_state
    _readiness_state = "initializing"
    try:
        initialize()
        recovered_evaluations = evaluations.recover_interrupted_evaluations()
        if recovered_evaluations:
            LOG.warning("Marked %s interrupted evaluation task(s) failed and retryable.", recovered_evaluations)
        recovered = recover_interrupted_indexes()
        if recovered:
            LOG.warning("Marked %s interrupted document indexing task(s) retryable.", recovered)
        _readiness_state = "ready"
        yield
    finally:
        _readiness_state = "unavailable"
        _readiness_qdrant_client.cache_clear()


app = FastAPI(title="ContextIQ", lifespan=lifespan)
origins = [value.strip() for value in os.getenv("FRONTEND_ORIGINS","http://localhost:5173").split(",") if value.strip()]
if any(not re.fullmatch(r"https?://[A-Za-z0-9.\-]+(?::[0-9]+)?", origin) for origin in origins):
    raise RuntimeError("FRONTEND_ORIGINS must contain exact HTTP(S) origins.")
if os.getenv("APP_ENV") == "production" and any(not origin.startswith("https://") for origin in origins):
    raise RuntimeError("Production CORS origins must use HTTPS.")
app.add_middleware(CORSMiddleware, allow_origins=origins,
                   allow_headers=["Authorization","Content-Type","Accept"],
                   expose_headers=["X-Request-ID"],
                   allow_methods=["GET","POST","PUT","DELETE"])


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # Pydantic's default error body can echo a submitted password or login verifier.
    errors = [{key: issue[key] for key in ("loc", "msg", "type")} for issue in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.middleware("http")
async def private_cache_control(request: Request, call_next):
    request.state.request_id = str(uuid4())
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request.state.request_id
    operational("http_request", request_id=request.state.request_id, duration_ms=round((time.perf_counter()-started)*1000))
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


async def evaluation_access(request: Request, uid=Depends(principal)):
    if request.url.path.startswith("/api/evaluation/benchmarks/"):
        return
    args = request.path_params
    if request.method == "POST":
        limit("eval:"+uid, 6)
        body = await request.json()
        thread = body.get("conversation_id") if isinstance(body,dict) else None
    elif "evaluation_id" in args:
        run = evaluations.get_evaluation_run(args["evaluation_id"])
        thread = run.conversation_id if run else None
    elif "answer_id" in args:
        snap = evaluations.get_answer_snapshot_by_id(args["answer_id"])
        thread = snap.conversation_id if snap else None
    else:
        thread = args.get("conversation_id")
    if not isinstance(thread, str):
        raise HTTPException(404, "Conversation not found.")
    check_owner(uid, thread)


app.include_router(evaluation_router, dependencies=[Depends(evaluation_access)])
private = APIRouter(prefix="/api/threads/{thread_id}", dependencies=[Depends(own_thread)])


class Credentials(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9_.-]{3,64}$")
    password: str = Field(min_length=8,max_length=128)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1,max_length=10000)
    model: str = MODELS[0]
    document_ids: list[str] | None = Field(default=None, max_length=100)
    submission_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    regenerate: bool = False


class Website(BaseModel):
    url: str = Field(max_length=2048)


class Feedback(BaseModel):
    rating: Literal["helpful","unhelpful","incorrect"]
    report: str = Field(default="",max_length=2000)


@app.get("/api/health")
def health():
    return {"status":"ok"}


def _dependency_checks():
    checks = {}
    try:
        if os.getenv("DATABASE_URL"):
            from workspace import workspace_pool, PostgresWorkspace
            with workspace_pool(os.environ["DATABASE_URL"]).connection(timeout=0.75) as raw:
                PostgresWorkspace(raw).execute("SELECT 1")
        else:
            conn = sqlite3.connect(Path(os.getenv("CONTEXTIQ_DATA", ".data")) / "workspace.sqlite", timeout=0.5)
            try: conn.execute("SELECT 1")
            finally: conn.close()
        checks["database"] = "ready"
    except Exception:
        checks["database"] = "unavailable"
    if os.getenv("QDRANT_URL", "").strip():
        try:
            _readiness_qdrant_client().get_collections()
            checks["qdrant"] = "ready"
        except Exception:
            checks["qdrant"] = "unavailable"
    else:
        checks["qdrant"] = "optional"
    return checks


@lru_cache(maxsize=1)
def _readiness_qdrant_client():
    """Dedicated metadata-only client; never shares retrieval transport settings."""
    from qdrant_client import QdrantClient
    timeout = min(1.5, max(0.1, float(os.getenv("READINESS_QDRANT_TIMEOUT_SECONDS", "0.75"))))
    url = os.getenv("QDRANT_URL", "").strip()
    key = os.getenv("QDRANT_API_KEY", "").strip() or None
    return QdrantClient(url=url, api_key=key, timeout=timeout, check_compatibility=False)


def _start_or_reuse_readiness_probe():
    """Submit at most one synchronous dependency probe at a time."""
    global _readiness_future
    with _readiness_lock:
        if _readiness_future is not None and not _readiness_future.done():
            return _readiness_future
        future = _readiness_executor.submit(_dependency_checks)
        _readiness_future = future
        def clear(completed):
            global _readiness_future
            with _readiness_lock:
                if _readiness_future is completed:
                    _readiness_future = None
        future.add_done_callback(clear)
        return future


@app.get("/api/ready")
async def readiness():
    """Lightweight readiness probe; checks configured durable dependencies only."""
    if _readiness_state == "initializing":
        return JSONResponse(status_code=503, content={"status":"initializing","checks":{}})
    if _readiness_state != "ready":
        return JSONResponse(status_code=503, content={"status":"unavailable","checks":{}})
    try:
        shared = _start_or_reuse_readiness_probe()
        checks = await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(shared)), timeout=2.5)
    except asyncio.TimeoutError:
        checks = {"probe":"timeout"}
    if not isinstance(checks, dict) or not checks or any(
        not isinstance(key, str) or value not in {"ready", "optional", "unavailable", "timeout"}
        for key, value in checks.items()
    ):
        checks = {"probe":"unavailable"}
    ready = all(value in {"ready", "optional"} for value in checks.values())
    return JSONResponse(status_code=200 if ready else 503,
                        content={"status":"ready" if ready else "unavailable", "checks":checks})


@app.get("/api/resume")
def resume():
    return FileResponse(RESUME,media_type="application/pdf",filename=RESUME.name)


@app.post("/api/session")
def session(request: Request):
    if not guests_enabled():
        raise HTTPException(403, "Personal workspaces are currently disabled.")
    limit("guest:"+request.client.host, 15)
    uid = str(uuid4())
    with db() as conn:
        conn.execute("INSERT INTO users(id) VALUES (?)",(uid,))
    return {"token":token(uid),"id":uid}


def guests_enabled():
    return os.getenv("ALLOW_GUEST_SESSIONS", "true").lower() == "true"


@app.post("/api/logout", status_code=204)
def logout(request: Request):
    revoke_session(request)
    return Response(status_code=204)


@app.post("/api/account")
def register(body: Credentials, uid=Depends(principal)):
    limit("register:"+uid,5)
    salt = secrets.token_bytes(16)
    try:
        with db() as conn:
            changed = conn.execute("UPDATE users SET name=?,password=?,salt=? WHERE id=? AND name IS NULL",
                (body.name.lower(),password_hash(body.password,salt),salt,uid)).rowcount
    except (sqlite3.IntegrityError, UniqueViolation):
        raise HTTPException(409,"Username unavailable.") from None
    if not changed:
        raise HTTPException(409,"Workspace already has a username.")
    return {"name":body.name}


@app.post("/api/login")
def login(body: Credentials, request: Request):
    limit("login:"+request.client.host,12)
    user = rows("SELECT * FROM users WHERE name=?",(body.name.lower(),))
    candidate = password_hash(body.password, user[0]["salt"] if user else bytes(16))
    if not user or not hmac.compare_digest(user[0]["password"],candidate):
        raise HTTPException(401,"Invalid username or password.")
    return {"token":token(user[0]["id"]),"id":user[0]["id"]}


@app.get("/api/profile")
def profile(uid=Depends(principal)):
    user = rows("SELECT name FROM users WHERE id=?",(uid,))[0]
    return {"id":uid,**user,"models":MODELS}


@app.get("/api/threads")
def list_threads(uid=Depends(principal)):
    return rows("SELECT id,title FROM threads WHERE owner=? ORDER BY created DESC",(uid,))


@app.post("/api/threads")
def create_thread(uid=Depends(principal)):
    limit("thread:"+uid,30)
    thread = str(uuid4())
    with db() as conn:
        conn.execute("INSERT INTO threads(id,owner,title,created) VALUES (?,?,?,?)",(thread,uid,"New chat",time.time()))
    return {"id":thread,"title":"New chat"}


@private.get("")
def history(thread_id: str):
    values = chatbot().get_state({"configurable":{"thread_id":thread_id}}).values
    snapshots = {s.answer_id:s for s in evaluations.list_answer_snapshots(thread_id)}
    messages = []
    for item in values.get("messages",[]):
        if isinstance(item,HumanMessage):
            messages.append({"role":"user","content":item.text})
        elif isinstance(item,AIMessage) and item.text and not item.tool_calls:
            snap = snapshots.get(item.id)
            messages.append({"role":"assistant","content":snap.answer if snap else item.text,"answer_id":item.id,
                             "sources":snap.contexts if snap else [],
                             "grounding_valid":snap.grounding_valid if snap else None,
                             "grounding_status":snap.grounding_status if snap else None,
                             "selected_route":snap.selected_route if snap else None,
                             "selected_document_ids":snap.selected_document_ids if snap else [],
                             "retrieval_status":snap.retrieval_status if snap else None,
                             "retrieval_counts":snap.retrieval_counts if snap else {},
                             "retrieved_chunk_count":snap.retrieved_chunk_count if snap else 0,
                             "evaluation_available":bool(snap and snap.contexts)})
    docs = doc_list(thread_id)
    return {"id":thread_id,"messages":messages,"documents":docs,"document":docs[-1] if docs else {}}


def erase_document(thread, doc):
    with db() as conn:
        current = conn.execute("""UPDATE docs SET status='deleting' WHERE id=? AND thread=?
            AND status NOT IN ('indexing','cancel_requested') RETURNING id""",(doc["id"],thread)).fetchone()
    if not current:
        raise HTTPException(409,"Wait for indexing to finish.")
    try:
        remove_vectors(thread_owner(thread), thread, doc["id"])
    except Exception as exc:
        # Some HTTP transport errors include raw request header values.
        LOG.warning("Document vector deletion failed (%s)", type(exc).__name__)
        with db() as conn:
            conn.execute("""UPDATE docs SET status='failed',error=? WHERE id=? AND thread=? AND status='deleting'""",
                         ("Vector storage is unavailable. Retry deletion shortly.", doc["id"], thread))
        raise HTTPException(503, "Document deletion could not reach vector storage. Try again shortly.") from None
    with db() as conn:
        conn.execute("DELETE FROM passages WHERE doc=? AND thread=?", (doc["id"],thread))
        conn.execute("DELETE FROM docs WHERE id=? AND thread=?", (doc["id"],thread))


@private.delete("")
def delete_thread(thread_id: str):
    with thread_lease(thread_id):
        for doc in doc_list(thread_id):
            erase_document(thread_id,doc)
        chatbot().checkpointer.delete_thread(thread_id)
        evaluations.delete_conversation(thread_id)
        with db() as conn:
            conn.execute("DELETE FROM threads WHERE id=?",(thread_id,))
    return {"deleted":True}


@private.get("/documents")
def documents(thread_id: str):
    return doc_list(thread_id)


def enqueue(thread, filename, data, background, *, synchronous=False):
    validate_upload(filename,data)
    filename = sanitize_filename(filename)
    id_ = str(uuid4())
    with thread_lease(thread), db() as conn:
        conn.execute("INSERT INTO docs(id,thread,filename,status,original,created) VALUES (?,?,?,'queued',?,?)",
                     (id_,thread,filename,data,time.time()))
    if synchronous:
        index_document(id_)
    else:
        dispatch_index(id_,background)
    return {"id":id_,"filename":filename,"status":"queued"}


def validate_upload(filename,data):
    if not data:
        raise HTTPException(400,"The uploaded file is empty.")
    suffix=Path(sanitize_filename(filename)).suffix.lower()
    if suffix not in SUFFIXES:
        raise HTTPException(415,"Unsupported document format.")
    limit=upload_limit_bytes(filename)
    if len(data)>limit:
        label="PDF" if suffix==".pdf" else "Image" if suffix in {".png",".jpg",".jpeg",".webp"} else "Document"
        size_mb=limit//(1024**2)
        raise HTTPException(413,f"{label} files must be {size_mb} MiB or smaller.")
    header=data[:4096]
    if suffix==".pdf" and b"%PDF-" not in header[:1024]:
        raise HTTPException(415,"The uploaded file is not a valid PDF.")
    if suffix in {".png",".jpg",".jpeg",".webp"}:
        import io
        import warnings
        from PIL import Image
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error",Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(data)) as image:
                    expected={".png":"PNG",".jpg":"JPEG",".jpeg":"JPEG",".webp":"WEBP"}[suffix]
                    if image.format != expected:
                        raise ValueError("Image content does not match its file extension.")
                    max_pixels=3_000_000 if low_memory_embedding() else 30_000_000
                    if image.width*image.height>max_pixels:
                        raise HTTPException(413,f"Image dimensions exceed the configured {max_pixels:,}-pixel processing limit.")
                    image.verify()
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(415,"The uploaded image is invalid or does not match its file extension.") from None
    elif suffix in {".docx",".xlsx"}:
        if not header.startswith(b"PK\x03\x04"):
            raise HTTPException(415,"The uploaded file content does not match the supported document format.")
    elif suffix in {".txt",".md",".csv",".html",".htm"}:
        try:
            sample=header.decode("utf-8-sig")
            if "\x00" in sample:
                raise ValueError
        except UnicodeDecodeError:
            raise HTTPException(415,"The uploaded file is not valid UTF-8 text.") from None


def _check_upload_size(filename,size):
    limit=upload_limit_bytes(filename)
    if size>limit:
        suffix=Path(sanitize_filename(filename)).suffix.lower()
        label="PDF" if suffix==".pdf" else "Image" if suffix in {".png",".jpg",".jpeg",".webp"} else "Document"
        raise HTTPException(413,f"{label} files must be {limit//(1024**2)} MiB or smaller.")
    return limit


async def read_upload(file,filename):
    """Validate a spooled multipart file and materialize it once, within its type limit."""
    limit=_check_upload_size(filename,file.size or 0)
    await file.seek(0)
    header=await file.read(4096)
    # Validate type and image dimensions before allocating a full in-memory copy.
    suffix=Path(sanitize_filename(filename)).suffix.lower()
    if suffix==".pdf" and b"%PDF-" not in header[:1024]:
        raise HTTPException(415,"The uploaded file is not a valid PDF.")
    if suffix in {".png",".jpg",".jpeg",".webp"}:
        _validate_image_header_and_dimensions(filename,header,file)
    await file.seek(0)
    data=await file.read(limit+1)
    if len(data)>limit:
        _check_upload_size(filename,len(data))
    return data


def _validate_image_header_and_dimensions(filename,header,file):
    # Pillow can inspect its format and dimensions without decoding pixels. Full
    # content verification runs once against the bounded payload before persistence.
    import warnings
    from PIL import Image
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error",Image.DecompressionBombWarning)
            file.file.seek(0)
            with Image.open(file.file) as image:
                expected={".png":"PNG",".jpg":"JPEG",".jpeg":"JPEG",".webp":"WEBP"}[Path(sanitize_filename(filename)).suffix.lower()]
                if image.format != expected:
                    raise ValueError("Image content does not match its file extension.")
                max_pixels=3_000_000 if low_memory_embedding() else 30_000_000
                if image.width*image.height>max_pixels:
                    raise HTTPException(413,f"Image dimensions exceed the configured {max_pixels:,}-pixel processing limit.")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(415,"The uploaded image is invalid or does not match its file extension.") from None
    finally:
        file.file.seek(0)


def read_upload_sync(file,filename):
    limit=_check_upload_size(filename,file.size or 0)
    file.file.seek(0)
    header=file.file.read(4096)
    suffix=Path(sanitize_filename(filename)).suffix.lower()
    if suffix==".pdf" and b"%PDF-" not in header[:1024]:
        raise HTTPException(415,"The uploaded file is not a valid PDF.")
    if suffix in {".png",".jpg",".jpeg",".webp"}:
        _validate_image_header_and_dimensions(filename,header,file)
    file.file.seek(0)
    data=file.file.read(limit+1)
    if len(data)>limit:
        _check_upload_size(filename,len(data))
    return data


def dispatch_index(id_, background):
    try:
        if os.getenv("REDIS_URL"):
            from jobs import run_index
            run_index.delay(id_)
        else:
            background.add_task(index_document,id_)
    except Exception:
        with db() as conn:
            conn.execute("UPDATE docs SET status='failed',error='Index queue unavailable.' WHERE id=?",(id_,))
        raise HTTPException(503,"Index queue unavailable.") from None


def sanitize_filename(filename):
    raw = Path(str(filename or "document").replace("\\", "/")).name
    raw = unicodedata.normalize("NFKC", raw)
    raw = "".join(char for char in raw if char.isprintable() and char not in '<>:"/\\|?*')
    return raw.strip(" .")[:255] or "document"


@private.post("/documents/{doc_id}/retry",status_code=202)
def retry_document(thread_id: str, doc_id: str, background: BackgroundTasks, uid=Depends(principal)):
    limit("upload:"+uid,12)
    expire_failed_originals(thread_id)
    with thread_lease(thread_id), db() as conn:
        current = conn.execute("SELECT status,original IS NOT NULL AS original_available FROM docs WHERE id=? AND thread=?",
                               (doc_id,thread_id)).fetchone()
        if not current:
            raise HTTPException(404,"Document not found.")
        if current["status"] != "failed":
            raise HTTPException(409,"Only failed documents can be retried.")
        if not current["original_available"]:
            raise HTTPException(409,"The original upload is unavailable. Re-upload this document.")
        result = conn.execute("""UPDATE docs SET status='queued',created=?,error=NULL WHERE id=? AND thread=?
            AND status='failed' AND original IS NOT NULL RETURNING id""",(time.time(),doc_id,thread_id)).fetchone()
        if not result:
            raise HTTPException(409,"Document state changed. Refresh the document list and try again.")
    dispatch_index(doc_id,background)
    return {"id":doc_id,"status":"queued"}


@private.post("/documents/{doc_id}/reupload",status_code=202)
async def reupload_document(thread_id: str, doc_id: str, background: BackgroundTasks,
                            file: UploadFile=File(...), uid=Depends(principal)):
    limit("upload:"+uid,12)
    filename=sanitize_filename(file.filename)
    data=await read_upload(file,filename)
    validate_upload(filename,data)
    with thread_lease(thread_id), db() as conn:
        current=conn.execute("SELECT status,original IS NOT NULL AS original_available FROM docs WHERE id=? AND thread=?",
                             (doc_id,thread_id)).fetchone()
        if not current:
            raise HTTPException(404,"Document not found.")
        if current["status"] != "failed" or current["original_available"]:
            raise HTTPException(409,"This document does not need re-uploading.")
        result=conn.execute("""UPDATE docs SET filename=?,original=?,status='queued',created=?,error=NULL
            WHERE id=? AND thread=? AND status='failed' AND original IS NULL RETURNING id""",
            (filename,data,time.time(),doc_id,thread_id)).fetchone()
        if not result:
            raise HTTPException(409,"Document state changed. Refresh the document list and try again.")
    dispatch_index(doc_id,background)
    return {"id":doc_id,"filename":filename,"status":"queued"}


@private.post("/documents/{doc_id}/reindex",status_code=202)
def reindex_document(thread_id: str, doc_id: str, background: BackgroundTasks, uid=Depends(principal)):
    limit("upload:"+uid,12)
    with thread_lease(thread_id), db() as conn:
        result=conn.execute("""UPDATE docs SET status='queued',created=?,error=NULL WHERE id=? AND thread=?
            AND status='ready' AND (vector_version<? OR embedding_model<>?) AND original IS NOT NULL RETURNING id""",
            (time.time(),doc_id,thread_id,VECTOR_VERSION,DENSE)).fetchone()
    if not result:
        raise HTTPException(404,"Document requiring a retrieval migration was not found.")
    dispatch_index(doc_id,background)
    return {"id":doc_id,"status":"queued"}


@private.post("/documents",status_code=202)
async def upload(thread_id: str, background: BackgroundTasks, file: UploadFile=File(...), uid=Depends(principal)):
    limit("upload:"+uid,12)
    filename = sanitize_filename(file.filename)
    if Path(filename).suffix.lower() not in SUFFIXES:
        raise HTTPException(415,"Unsupported document format.")
    return enqueue(thread_id,filename,await read_upload(file,filename),background)


@private.post("/pdf")
def legacy_pdf(thread_id: str, file: UploadFile=File(...), uid=Depends(principal)):
    limit("upload:"+uid,12)
    name = sanitize_filename(file.filename)
    if Path(name).suffix.lower() != ".pdf":
        raise HTTPException(415,"Choose a PDF.")
    item = enqueue(thread_id,name,read_upload_sync(file,name),None,synchronous=True)
    result = next(d for d in doc_list(thread_id) if d["id"]==item["id"])
    if result["status"]!="ready":
        raise HTTPException(422,result["error"])
    return {**result,"documents":result["pages"]}


@private.post("/websites",status_code=202)
def website(thread_id: str, body: Website, background: BackgroundTasks, uid=Depends(principal)):
    limit("upload:"+uid,12)
    try:
        url = urlsplit(body.url)
        hostname = (url.hostname or "").rstrip(".").lower()
        if url.scheme != "https" or "." not in hostname or url.username or url.password or url.port not in (None,443):
            raise ValueError()
        if hostname.endswith((".localhost",".local",".internal",".test",".invalid")):
            raise ValueError()
        if all(part.isdecimal() for part in hostname.split(".")) and not ipaddress.ip_address(hostname).is_global:
            raise ValueError()
    except ValueError:
        raise HTTPException(422,"Enter a public HTTPS website.")
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        raise HTTPException(503,"Website import requires Tavily.")
    try:
        res = requests.post("https://api.tavily.com/extract",headers={"Authorization":"Bearer "+key},
                            json={"urls":[body.url],"format":"markdown"},timeout=30)
        res.raise_for_status()
        content = res.json()["results"][0]["raw_content"]
    except (requests.RequestException,KeyError,IndexError,ValueError):
        raise HTTPException(422,"Could not extract this website.") from None
    return enqueue(thread_id,url.hostname+".md",(body.url+"\n\n"+content).encode(),background)


@private.get("/documents/{doc_id}/preview")
def preview(thread_id: str, doc_id: str, page: int = 1):
    import pymupdf

    docs = rows("SELECT filename,original FROM docs WHERE id=? AND thread=?",(doc_id,thread_id))
    if not docs or not docs[0]["filename"].lower().endswith(".pdf") or not docs[0]["original"]:
        raise HTTPException(404,"Original PDF unavailable.")
    try:
        with pymupdf.open(stream=docs[0]["original"],filetype="pdf") as pdf:
            if not 1 <= page <= len(pdf) or pdf.needs_pass:
                raise ValueError()
            selected = pdf[page-1]
            scale = min(2, 1400 / max(selected.rect.width,selected.rect.height))
            image = selected.get_pixmap(matrix=pymupdf.Matrix(scale,scale),alpha=False).tobytes("png")
    except (ValueError, RuntimeError):
        raise HTTPException(422,"This PDF page could not be rendered.") from None
    return Response(image,media_type="image/png",
                    headers={"Cache-Control":"private, no-store","X-Content-Type-Options":"nosniff"})


@private.get("/documents/{doc_id}/file")
def original_pdf(thread_id: str, doc_id: str):
    docs = rows("SELECT filename,original FROM docs WHERE id=? AND thread=?",(doc_id,thread_id))
    if not docs or not docs[0]["filename"].lower().endswith(".pdf") or not docs[0]["original"]:
        raise HTTPException(404,"Original PDF unavailable.")
    data = docs[0]["original"]
    if b"%PDF-" not in data[:1024]:
        raise HTTPException(404,"Original PDF unavailable.")
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", docs[0]["filename"])
    return Response(data,media_type="application/pdf",headers={
        "Content-Disposition":f'inline; filename="{safe_name}"',
        "Cache-Control":"private, no-store","X-Content-Type-Options":"nosniff",
    })


@private.get("/answers/{answer_id}/sources/{citation_id}")
def source_excerpt(thread_id: str, answer_id: str, citation_id: int):
    snapshot = evaluations.get_answer_snapshot(answer_id,thread_id)
    if not snapshot or citation_id < 1:
        raise HTTPException(404,"Cited source unavailable.")
    for position, context in enumerate(snapshot.contexts,1):
        metadata = context.metadata
        if metadata.get("citation_id",position) != citation_id:
            continue
        source_type = metadata.get("source_type","document")
        if source_type == "resume":
            return {"citation_id":citation_id,"document_id":metadata.get("document_id"),
                    "chunk_id":metadata.get("chunk_id"),
                    "filename":metadata.get("source_filename",metadata.get("source_file")),
                    "page_number":metadata.get("page_number",metadata.get("page")),
                    "section":metadata.get("section"),"excerpt":context.content,
                    "available":RESUME.is_file()}
        if source_type != "document":
            raise HTTPException(404,"This citation is an external source.")
        doc_id = metadata.get("document_id")
        docs = rows("SELECT status FROM docs WHERE id=? AND thread=?",(doc_id,thread_id)) if doc_id else []
        if not docs:
            raise HTTPException(404,"The original source document is no longer available.")
        return {"citation_id":citation_id,"document_id":doc_id,
                "chunk_id":metadata.get("chunk_id"),
                "filename":metadata.get("source_filename",metadata.get("source_file")),
                "page_number":metadata.get("page_number",metadata.get("page")),
                "section":metadata.get("section"),"excerpt":context.content,
                "available":docs[0]["status"] == "ready"}
    raise HTTPException(404,"Cited source unavailable.")


@private.get("/answers/{answer_id}/analytics")
def answer_analytics(thread_id: str, answer_id: str):
    snapshot = evaluations.get_answer_snapshot(answer_id, thread_id)
    if snapshot is None:
        raise HTTPException(404,"Answer not found for this conversation.")
    records = rows("SELECT model,latency,inputs,outputs,cost FROM usage WHERE answer=? AND thread=?",
                   (answer_id,thread_id))
    record = records[0] if records else {}
    inputs, outputs = record.get("inputs"), record.get("outputs")
    if inputs is not None and outputs is not None:
        token_status = "complete"
    elif inputs is not None or outputs is not None:
        token_status = "partial"
    else:
        token_status = "unavailable"
    total = (inputs or 0)+(outputs or 0) if token_status != "unavailable" else None
    cost = record.get("cost")
    if cost is None and token_status == "complete" and record.get("model"):
        cost = calculate_answer_usage(
            {record["model"]: {"input_tokens": inputs, "output_tokens": outputs}},
            record["model"], model_prices(),
        )["cost_usd"]
    grounding = snapshot.grounding_status
    if grounding is None and snapshot.selected_route == "general":
        grounding = "not_applicable"
    elif grounding is None and snapshot.grounding_valid is True:
        grounding = "verified"
    elif grounding is None and snapshot.grounding_valid is False:
        grounding = ("insufficient_evidence" if snapshot.retrieval_status == "insufficient_evidence"
                     else "failed")
    return {"answer_id":answer_id,
            "response_time_seconds":record.get("latency")/1000 if record.get("latency") is not None else None,
            "input_tokens":inputs,"output_tokens":outputs,"total_tokens":total,
            "token_usage_status":token_status,
            "estimated_cost_usd":cost,
            "grounding_status":grounding or "not_available"}


@private.delete("/documents/{doc_id}")
def delete_document(thread_id: str, doc_id: str):
    with thread_lease(thread_id):
        doc = next((d for d in doc_list(thread_id) if d["id"]==doc_id),None)
        if not doc:
            raise HTTPException(404,"Document not found.")
        status = doc["status"]
        if status == "indexing":
            with db() as conn:
                requested = conn.execute("UPDATE docs SET status='cancel_requested' WHERE id=? AND thread=? AND status='indexing'",
                                         (doc_id,thread_id)).rowcount
            if requested:
                return JSONResponse(status_code=202,content={"deleted":False,"status":"cancelling"})
            status = next((d["status"] for d in doc_list(thread_id) if d["id"]==doc_id),None)
        if status == "cancel_requested":
            return JSONResponse(status_code=202,content={"deleted":False,"status":"cancelling"})
        if status == "queued":
            # Claim queued deletion before the background task can transition it
            # to indexing. If the worker already claimed it, request cancellation.
            with db() as conn:
                claimed = conn.execute("UPDATE docs SET status='deleting' WHERE id=? AND thread=? AND status='queued'",
                                       (doc_id,thread_id)).rowcount
            if not claimed:
                current = next((d["status"] for d in doc_list(thread_id) if d["id"]==doc_id),None)
                if current == "indexing":
                    with db() as conn:
                        requested = conn.execute("UPDATE docs SET status='cancel_requested' WHERE id=? AND thread=? AND status='indexing'",
                                                 (doc_id,thread_id)).rowcount
                    if requested:
                        return JSONResponse(status_code=202,content={"deleted":False,"status":"cancelling"})
                elif current == "cancel_requested":
                    return JSONResponse(status_code=202,content={"deleted":False,"status":"cancelling"})
                else:
                    raise HTTPException(409,"Document state changed. Try deleting it again.")
        erase_document(thread_id,doc)
    return {"deleted":True}


def run_turn(uid, thread, body, listener, request_id=None):
    with thread_lease(thread):
        check_owner(uid, thread)
        # Recheck under the conversation lease so indexing/deletion cannot race
        # the earlier HTTP validation and silently broaden the retrieval scope.
        validate_document_scope(thread,body.document_ids)
        started = time.perf_counter()
        meter = UsageMetadataCallbackHandler()
        trace = []
        observer = ExecutionTrace(request_id or str(uuid4()), thread)
        def traced_listener(kind, value):
            if kind == "node" and isinstance(value, dict):
                trace.append(value.copy())
                observer.node(value)
            listener(kind, value)
        settings = agent_config()
        config = {"configurable":{"thread_id":thread,"user_id":uid,"model":body.model,
                                  "document_ids":body.document_ids,
                                  "listener":traced_listener,
                                  "deadline":time.monotonic()+settings["timeout_seconds"]},
                  "callbacks":[meter, observer],"run_id":observer.run_id,"run_name":"ContextIQ adaptive RAG","tags":["contextiq"],
                  "recursion_limit":20+12*(settings["max_retrieval_retries"]+settings["max_generation_retries"])}
        try:
            # Disable automatic content-bearing tracing; the safe callback exports metadata only.
            with tracing_context(enabled=False):
                incoming = HumanMessage(content=body.message.strip(), id=body.submission_id)
                if body.regenerate:
                    state = chatbot().get_state(config)
                    history = list(state.values.get("messages", []))
                    previous_user = next((item for item in reversed(history) if isinstance(item, HumanMessage)), None)
                    if previous_user is None or previous_user.text != body.message.strip():
                        raise HTTPException(409,"The latest question cannot be regenerated.")
                    latest_assistant = next((item for item in reversed(history) if isinstance(item, AIMessage)), None)
                    if latest_assistant is not None:
                        chatbot().update_state(config,{"messages":[RemoveMessage(id=latest_assistant.id)]})
                    incoming = HumanMessage(content=body.message.strip(),id=previous_user.id)
                result = chatbot().invoke({"messages":[incoming]},config)
            generation_latency_ms = round(1000*(time.perf_counter()-started), 2)
        except BaseException:
            if not body.regenerate and 'incoming' in locals() and incoming.id:
                try:
                    checkpoint = chatbot().get_state(config)
                    if any(message.id == incoming.id for message in checkpoint.values.get("messages", [])):
                        chatbot().update_state(config, {"messages": [RemoveMessage(id=incoming.id)]})
                except Exception as cleanup_error:
                    LOG.warning("Failed to remove incomplete user turn (%s)",type(cleanup_error).__name__)
            observer.finish()
            raise
        if result.get("error_status") == "generation_failed":
            failed_answer = result.get("messages", [])[-1] if result.get("messages") else None
            failed_messages = []
            if isinstance(failed_answer, AIMessage) and failed_answer.id:
                failed_messages.append(RemoveMessage(id=failed_answer.id))
            if not body.regenerate and incoming.id:
                failed_messages.append(RemoveMessage(id=incoming.id))
            if failed_messages:
                chatbot().update_state(config, {"messages": failed_messages})
            observer.finish(result, model=body.model, status="generation_failed")
            raise HTTPException(502, "The model provider could not generate an answer. Please try again.")
        answer = result["messages"][-1]
        contexts = [RetrievedContext(**e) for e in result.get("evidence",[])]
        grounding_valid = result.get("grounding_valid")
        if not isinstance(grounding_valid, bool):
            grounding_valid = None
        selected_route=result.get("selected_route")
        selected_document_ids=(list(body.document_ids) if body.document_ids is not None
                               else list(result.get("authorized_document_scope",[]) or []))
        if selected_route != "documents":
            selected_document_ids=[]
        retrieval_status=result.get("retrieval_status") or ("retrieved" if contexts else "not_performed")
        retrieval_counts=result.get("retrieval_counts")
        if not isinstance(retrieval_counts,dict):
            retrieval_counts={"retrieved":len(contexts)}
        termination_status=result.get("termination_status")
        if selected_route == "general":
            grounding_status = "not_applicable"
        elif termination_status == "tool_failed":
            grounding_status = "failed"
        elif grounding_valid is True:
            grounding_status = "verified"
        elif termination_status == "abstained" and retrieval_status == "insufficient_evidence":
            grounding_status = "insufficient_evidence"
        elif grounding_valid is False:
            grounding_status = "failed"
        else:
            grounding_status = "not_available"
        evaluations.save_answer_snapshot(answer_id=answer.id,conversation_id=thread,question=body.message,
                                         answer=answer.text,contexts=contexts,grounding_valid=grounding_valid,
                                         grounding_status=grounding_status,
                                         selected_route=selected_route,selected_document_ids=selected_document_ids,
                                         retrieval_status=retrieval_status,
                                         retrieval_counts=retrieval_counts)
        usage_summary = calculate_answer_usage(meter.usage_metadata, body.model, model_prices())
        inp, out, cost = (usage_summary["input_tokens"], usage_summary["output_tokens"],
                          usage_summary["cost_usd"])
        observer.finish(result, model=body.model, input_tokens=inp, output_tokens=out, cost_usd=cost)
        evaluations.save_generation_trace(answer.id, thread, observer.run_id)
        with db() as conn:
            conn.execute("""INSERT INTO usage(answer,thread,model,latency,inputs,outputs,cost,retrieved)
                         VALUES (?,?,?,?,?,?,?,?)""",(answer.id,thread,body.model,generation_latency_ms,inp,out,cost,len(contexts)))
            conn.execute("UPDATE threads SET title=? WHERE id=? AND title='New chat'",(body.message.strip()[:48],thread))
        return {"answer":answer.text,"answer_id":answer.id,"sources":[c.model_dump() for c in contexts],
                "grounding_valid":grounding_valid,"grounding_status":grounding_status,
                "selected_route":selected_route,"retrieval_status":retrieval_status,
                "selected_document_ids":selected_document_ids,
                "retrieval_counts":retrieval_counts,"retrieved_chunk_count":len(contexts),
                "evaluation_available":bool(contexts),"latency_ms":generation_latency_ms,"input_tokens":inp,
                "output_tokens":out,"token_usage_status":usage_summary["token_usage_status"],
                "cost_usd":cost,"node_trace":trace,"generation_trace_id":observer.run_id}


def calculate_answer_usage(usage_metadata, requested_model, rates_by_model):
    """Aggregate provider-reported tokens and priced usage for one graph execution."""
    usage_items = [(str(name), data) for name, data in usage_metadata.items() if isinstance(data,dict)]
    def token_total(field):
        available = [data.get(field) for _,data in usage_items
                     if isinstance(data.get(field), int) and not isinstance(data.get(field),bool)
                     and data.get(field) >= 0]
        complete = bool(usage_items) and len(available) == len(usage_items)
        return (sum(available) if available else None), complete
    inputs, input_complete = token_total("input_tokens")
    outputs, output_complete = token_total("output_tokens")
    complete = input_complete and output_complete
    status = "complete" if complete else "partial" if inputs is not None or outputs is not None else "unavailable"
    cost = None
    if complete:
        model_costs = []
        for name,data in usage_items:
            rates = rates_by_model.get(name)
            if rates is None and len(usage_items) == 1:
                rates = rates_by_model.get(requested_model)
            if rates is None:
                model_costs = []
                break
            model_costs.append((data["input_tokens"]*rates[0]+data["output_tokens"]*rates[1])/1e6)
        if model_costs:
            cost = sum(model_costs)
    return {"input_tokens":inputs,"output_tokens":outputs,"token_usage_status":status,"cost_usd":cost}


def model_prices():
    try:
        prices = {}
        for name, (input_rate, output_rate) in json.loads(os.getenv("MODEL_PRICES_JSON","{}")).items():
            rates = (float(input_rate), float(output_rate))
            if all(math.isfinite(rate) and rate >= 0 for rate in rates):
                prices[name] = rates
        return prices
    except (AttributeError, TypeError, ValueError):
        LOG.warning("MODEL_PRICES_JSON must map model names to input and output rates.")
        return {}


def validate_document_scope(thread_id, requested_ids):
    """Fail closed when the client names any document outside the ready thread scope."""
    if requested_ids is None or not requested_ids:
        return
    if len(set(requested_ids)) != len(requested_ids):
        raise HTTPException(422,"Selected document IDs must be unique.")
    placeholders=",".join("?" for _ in requested_ids)
    selected=rows(
        f"SELECT id,filename,status FROM docs WHERE thread=? AND id IN ({placeholders})",
        (thread_id,*requested_ids),
    )
    found={item["id"] for item in selected}
    if found != set(requested_ids):
        # This also covers documents owned by another conversation without
        # disclosing which ID exists elsewhere.
        raise HTTPException(404,"One or more selected documents were not found in this conversation.")
    by_id={item["id"]:item for item in selected}
    waiting=[by_id[id_] for id_ in requested_ids if by_id[id_]["status"] in {"queued","indexing"}]
    failed=[by_id[id_] for id_ in requested_ids if by_id[id_]["status"] == "failed"]
    unavailable=[by_id[id_] for id_ in requested_ids
                 if by_id[id_]["status"] not in {"ready","queued","indexing","failed"}]
    if waiting:
        raise HTTPException(409,detail={
            "code":"documents_processing","retriable":True,
            "message":"Wait for the selected document indexing to finish before asking.",
            "documents":[{"document_id":item["id"],"filename":item["filename"],"status":item["status"]}
                         for item in waiting],
        })
    if failed:
        raise HTTPException(409,detail={
            "code":"documents_failed","retriable":True,
            "message":"A selected document failed to index. Retry or re-upload it before asking.",
            "documents":[{"document_id":item["id"],"filename":item["filename"],"status":item["status"]}
                         for item in failed],
        })
    if unavailable:
        raise HTTPException(409,detail={
            "code":"documents_unavailable","retriable":False,
            "message":"A selected document is being removed or is unavailable. Refresh the document list.",
            "documents":[{"document_id":item["id"],"filename":item["filename"],"status":item["status"]}
                         for item in unavailable],
        })


@private.post("/messages")
def send(thread_id: str, body: ChatRequest, request: Request, uid=Depends(principal)):
    limit("chat:"+uid,20)
    if not body.message.strip() or body.model not in MODELS:
        raise HTTPException(422,"Enter a message and select a supported model.")
    validate_document_scope(thread_id,body.document_ids)
    if "application/x-ndjson" not in request.headers.get("accept",""):
        try:
            return run_turn(uid,thread_id,body,lambda *_:None,request.state.request_id)
        except HTTPException:
            raise
        except TimeoutError:
            raise HTTPException(504, "Chat timed out. Please try again.") from None
        except RateLimitError:
            raise HTTPException(503, "The model provider is busy. Please try again shortly.") from None
        except Exception as exc:
            LOG.warning("Chat failed (%s)",type(exc).__name__)
            raise HTTPException(502,"Chat failed. Check the model provider and workspace services.") from None
    events = queue.Queue(maxsize=128)
    disconnected = threading.Event()

    class StreamDisconnected(Exception):
        pass

    def emit(kind,value):
        payload = json.dumps({"type":kind,"value":value})+"\n"
        while not disconnected.is_set():
            try:
                events.put(payload, timeout=0.1)
                return
            except queue.Full:
                continue

    def listener(kind, value):
        if disconnected.is_set():
            raise StreamDisconnected()
        emit(kind, value)
        if disconnected.is_set():
            raise StreamDisconnected()

    def produce():
        try:
            emit("answer",run_turn(uid,thread_id,body,listener,request.state.request_id))
        except TimeoutError:
            emit("error","Chat timed out. Please try again.")
        except RateLimitError:
            emit("error","The model provider is busy. Please try again shortly.")
        except StreamDisconnected:
            pass
        except Exception as exc:
            LOG.warning("Chat failed (%s)",type(exc).__name__)
            detail=exc.detail if isinstance(exc,HTTPException) else None
            message=detail if isinstance(detail,str) else detail.get("message") if isinstance(detail,dict) else None
            emit("error",message or "Chat failed. Check the model provider and workspace services.")
        finally:
            while not disconnected.is_set():
                try:
                    events.put(None, timeout=0.1)
                    break
                except queue.Full:
                    continue

    async def stream_events():
        try:
            while True:
                if await request.is_disconnected():
                    disconnected.set()
                    return
                try:
                    item = events.get_nowait()
                except queue.Empty:
                    await asyncio.sleep(0.05)
                    continue
                if item is None:
                    return
                yield item
        finally:
            disconnected.set()

    threading.Thread(target=produce,daemon=True).start()
    return StreamingResponse(stream_events(),media_type="application/x-ndjson",
                             headers={"Cache-Control":"no-store","X-Accel-Buffering":"no"})


@private.put("/feedback/{answer_id}")
def feedback(thread_id: str,answer_id: str,body: Feedback):
    with db() as conn:
        changed = conn.execute("UPDATE usage SET feedback=?,report=? WHERE thread=? AND answer=?",
                               (body.rating,body.report,thread_id,answer_id)).rowcount
    if not changed:
        raise HTTPException(404,"Answer not found.")
    return {"saved":True}


@app.get("/api/analytics")
def analytics(uid=Depends(principal)):
    usage = rows("""SELECT COUNT(*) AS answers,AVG(latency) AS latency_ms,SUM(inputs) AS input_tokens,
                 SUM(outputs) AS output_tokens,SUM(cost) AS estimated_usd,COUNT(cost) AS priced_answers,
                 AVG(retrieved) AS passages,COUNT(feedback) AS feedback FROM usage u JOIN threads t ON t.id=u.thread
                 WHERE t.owner=?""",(uid,))[0]
    scores = {}
    for thread in list_threads(uid):
        for run in evaluations.list_evaluation_runs_for_conversation(thread["id"]):
            result = evaluations.get_evaluation_result(run.evaluation_id)
            for m in result.metrics if result else []:
                if m.score is not None:
                    scores.setdefault(m.metric_name,[]).append(m.score)
    return {**usage,"metrics":{k:sum(v)/len(v) for k,v in scores.items()}}


app.include_router(private)
if (DIST/"assets").is_dir():
    app.mount("/assets",StaticFiles(directory=DIST/"assets"),name="assets")


@app.get("/")
def frontend():
    if not (DIST/"index.html").is_file():
        raise HTTPException(503,"Build the frontend first.")
    return FileResponse(DIST/"index.html")
