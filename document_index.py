"""Document ingestion and retrieval. Only ready documents enter either search branch."""
import csv
import gc
import hashlib
import io
import json
import logging
import math
import os
import re
import subprocess
import shutil
import time
import zipfile
from collections import Counter
from functools import lru_cache
from pathlib import Path
from threading import Lock
from uuid import UUID, uuid5


def low_memory_embedding():
    return os.getenv("EMBEDDING_LOW_MEMORY", os.getenv("RENDER", "")).lower() == "true"


# Qdrant can import FastEmbed while loading, so choose the download backend first.
if low_memory_embedding():
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient, models

from workspace import DATA, check_owner, db, postgres_enabled, rows, thread_owner

LOG = logging.getLogger(__name__)
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "local").strip().lower()
if EMBEDDING_PROVIDER not in {"local", "qdrant_cloud"}:
    raise RuntimeError("EMBEDDING_PROVIDER must be 'local' or 'qdrant_cloud'.")
_default_dense = ("sentence-transformers/all-minilm-l6-v2" if EMBEDDING_PROVIDER == "qdrant_cloud"
                  else "BAAI/bge-small-en-v1.5")
DENSE = os.getenv("RETRIEVAL_DENSE_MODEL", _default_dense).strip()
EMBEDDING_DIMENSIONS = {"BAAI/bge-small-en-v1.5":384,"BAAI/bge-base-en-v1.5":768,
                        "sentence-transformers/all-minilm-l6-v2":384}
COLLECTION = os.getenv("CONTEXTIQ_COLLECTION", "contextiq_hybrid_v2")
LEGACY_COLLECTION = os.getenv("CONTEXTIQ_LEGACY_COLLECTION", "rag-chatbot-documents")
VECTOR_VERSION = 3 if EMBEDDING_PROVIDER == "qdrant_cloud" else 2
SUFFIXES = {".pdf", ".docx", ".csv", ".xlsx", ".png", ".jpeg", ".jpg", ".webp", ".txt", ".md", ".html", ".htm"}


def _upload_limit_mb(name, default):
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise RuntimeError(f"{name} must be a positive whole number of MiB.") from None
    if value < 1:
        raise RuntimeError(f"{name} must be a positive whole number of MiB.")
    return value


MAX_PDF_SIZE_MB = _upload_limit_mb("MAX_PDF_SIZE_MB", 100)
MAX_IMAGE_SIZE_MB = _upload_limit_mb("MAX_IMAGE_SIZE_MB", 10)
MAX_PDF_BYTES = MAX_PDF_SIZE_MB * 1024**2
MAX_IMAGE_BYTES = MAX_IMAGE_SIZE_MB * 1024**2
# Keep the established limit for supported non-PDF, non-image documents.
MAX_BYTES = 25 * 1024**2
IMAGE_SUFFIXES = {".png", ".jpeg", ".jpg", ".webp"}


def upload_limit_bytes(filename):
    suffix = Path(str(filename or "")).suffix.lower()
    if suffix == ".pdf":
        return MAX_PDF_BYTES
    if suffix in IMAGE_SUFFIXES:
        return MAX_IMAGE_BYTES
    return MAX_BYTES


_dense_inference_lock = Lock()


@lru_cache(maxsize=8)
def _tesseract_runtime(configured_command, language, tessdata_prefix):
    """Resolve and validate the OCR executable and requested traineddata once per config."""
    if not re.fullmatch(r"[A-Za-z0-9_]+(?:\+[A-Za-z0-9_]+)*", language):
        raise ValueError("OCR language configuration is invalid.")
    command = os.path.expandvars(os.path.expanduser(configured_command.strip())) if configured_command else "tesseract"
    executable = command if Path(command).is_file() else shutil.which(command)
    if not executable:
        raise ValueError("OCR needs the Tesseract executable on the worker. Set TESSERACT_CMD to its path.")
    env = os.environ.copy()
    if tessdata_prefix:
        tessdata = Path(os.path.expandvars(os.path.expanduser(tessdata_prefix)))
        if not tessdata.is_dir():
            raise ValueError("The configured Tesseract language-data directory is unavailable.")
        env["TESSDATA_PREFIX"] = str(tessdata)
    try:
        listed = subprocess.run([executable, "--list-langs"], capture_output=True, text=True,
                                check=False, timeout=15, env=env)
    except (OSError, subprocess.TimeoutExpired):
        raise ValueError("Tesseract could not start on the worker.") from None
    if listed.returncode != 0:
        raise ValueError("Tesseract language data could not be loaded on the worker.")
    available = {line.strip() for line in (listed.stdout or "").splitlines() if line.strip()}
    required = set(language.split("+"))
    if not required.issubset(available):
        raise ValueError("Required Tesseract OCR language data is unavailable on the worker.")
    return executable


def ocr(image):
    max_pixels = 3_000_000 if low_memory_embedding() else 30_000_000
    if image.width * image.height > max_pixels:
        raise ValueError("Image exceeds the OCR pixel limit.")
    language = os.getenv("TESSERACT_LANG", "eng").strip() or "eng"
    configured_command = os.getenv("TESSERACT_CMD", "").strip()
    tessdata_prefix = os.getenv("TESSDATA_PREFIX", "").strip()
    executable = _tesseract_runtime(configured_command, language, tessdata_prefix)
    env = os.environ.copy()
    if tessdata_prefix:
        env["TESSDATA_PREFIX"] = os.path.expandvars(os.path.expanduser(tessdata_prefix))
    stream = io.BytesIO()
    image.convert("RGB").save(stream, format="PNG")
    try:
        result = subprocess.run([executable, "stdin", "stdout", "-l", language], input=stream.getvalue(),
                                capture_output=True, check=True, timeout=60, env=env)
    except subprocess.TimeoutExpired:
        raise ValueError("Image OCR timed out on the worker.") from None
    except (OSError, subprocess.CalledProcessError):
        raise ValueError("Tesseract could not extract text from this image.") from None
    return result.stdout.decode("utf-8")


def parse(data, filename):
    from PIL import Image
    ext = Path(filename).suffix.lower()
    extract_pdf_tables = os.getenv("PDF_TABLE_EXTRACTION", "false").strip().lower() in {"1", "true", "yes", "on"}
    if ext in {".docx", ".xlsx"}:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if sum(item.file_size for item in archive.infolist()) > 80 * 1024**2:
                raise ValueError("Expanded document exceeds 80 MB.")
    if ext == ".pdf":
        import pymupdf
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            if len(pdf) > 500 or pdf.needs_pass:
                raise ValueError("Choose an unlocked PDF of at most 500 pages.")
            for page in pdf:
                body = page.get_text(sort=True).strip()
                if not body:
                    max_pixels = 3_000_000 if low_memory_embedding() else 30_000_000
                    if page.rect.width * page.rect.height * 4 > max_pixels:
                        raise ValueError("PDF page exceeds the OCR pixel limit.")
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
                    body = ocr(Image.open(io.BytesIO(pix.tobytes("png"))))
                # PyMuPDF table detection can dominate ingestion time on
                # illustrated PDFs. Text extraction already preserves cell
                # contents; run geometric table reconstruction only when an
                # operator explicitly enables it for table-heavy documents.
                elif extract_pdf_tables and hasattr(page, "find_tables"):
                    tables = page.find_tables().tables
                    body += "\n" + "\n".join(table.to_markdown() for table in tables)
                yield body
    elif ext == ".docx":
        from docx import Document as WordDocument
        doc = WordDocument(io.BytesIO(data))
        yield "\n".join([p.text for p in doc.paragraphs] +
                        [" | ".join(c.text for c in row.cells) for table in doc.tables for row in table.rows])
    elif ext == ".xlsx":
        from openpyxl import load_workbook
        book = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        try:
            for sheet in book:
                yield sheet.title + "\n" + "\n".join(" | ".join(str(v) if v is not None else "" for v in row)
                                                       for row in sheet.values)
        finally:
            book.close()
    elif ext in {".png", ".jpg", ".jpeg", ".webp"}:
        with Image.open(io.BytesIO(data)) as image:
            yield ocr(image)
    elif ext == ".csv":
        yield "\n".join(" | ".join(row) for row in csv.reader(io.StringIO(data.decode("utf-8-sig"))))
    elif ext in {".html", ".htm"}:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(data, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        yield soup.get_text("\n", strip=True)
    elif ext in {".txt", ".md"}:
        yield data.decode("utf-8-sig")
    else:
        raise ValueError("Unsupported document type.")


def pdf_page_sections(data, filename):
    """Map original 1-based PDF page numbers to their nearest outline section."""
    if Path(filename).suffix.lower() != ".pdf":
        return {}
    import pymupdf

    sections = {}
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        hierarchy = []
        outline = []
        for level, title, page, *_rest in pdf.get_toc():
            level, page, title = int(level), int(page), " ".join(str(title).split())
            if page < 1 or not title:
                continue
            hierarchy = hierarchy[:max(0,level-1)]
            hierarchy.append(title)
            outline.append((page," > ".join(hierarchy)))
        outline.sort(key=lambda item:item[0])
        current = ""
        cursor = 0
        for page_number in range(1, len(pdf) + 1):
            while cursor < len(outline) and outline[cursor][0] <= page_number:
                current = outline[cursor][1]
                cursor += 1
            if current:
                sections[page_number] = current[:500]
    return sections


@lru_cache(maxsize=1)
def vectors():
    url = os.getenv("QDRANT_URL","").strip()
    if url:
        api_key = os.getenv("QDRANT_API_KEY", "").strip()
        options = {"cloud_inference": True} if EMBEDDING_PROVIDER == "qdrant_cloud" else {}
        return QdrantClient(url=url, api_key=api_key or None, timeout=45, **options)
    return QdrantClient(path=str(DATA / "qdrant"))


@lru_cache(maxsize=1)
def dense_model():
    return _load_dense_model()


def _load_dense_model(*, lazy_load=False):
    from fastembed import TextEmbedding
    cache_dir=os.getenv("FASTEMBED_CACHE_PATH",str(DATA/"models"))
    path=cached_model_path(DENSE,TextEmbedding.list_supported_models(),cache_dir)
    options={"specific_model_path":str(path),"local_files_only":True} if path else {}
    low_memory = low_memory_embedding()
    return TextEmbedding(model_name=DENSE, threads=1 if low_memory else 2, cache_dir=cache_dir,
                         lazy_load=lazy_load, enable_cpu_mem_arena=not low_memory, **options)


def prefetch_dense_model():
    """Fetch local weights during build; cloud inference keeps model weights off the web worker."""
    if EMBEDDING_PROVIDER == "qdrant_cloud":
        return
    _load_dense_model(lazy_load=True)


def release_dense_model():
    """Drop cached ONNX sessions after low-memory work so they do not stay resident."""
    if not low_memory_embedding():
        return
    with _dense_inference_lock:
        clear_cache = getattr(dense_model, "cache_clear", None)
        if clear_cache:
            clear_cache()
    gc.collect()


def embed_passages(texts):
    if EMBEDDING_PROVIDER == "qdrant_cloud":
        return [models.Document(text=text, model=DENSE) for text in texts]
    # Keep this lock through iteration: FastEmbed evaluates the generator lazily.
    with _dense_inference_lock:
        return list(dense_model().passage_embed(texts, batch_size=embedding_batch_size()))


def embedding_batch_size():
    """Bound local inference memory while batching remote Qdrant inference calls."""
    # Render's low-memory setting protects the web worker's local ONNX runtime.
    # Qdrant Cloud performs dense inference remotely, so sending a batch avoids
    # one network round-trip per passage without increasing local model memory.
    default = 16 if EMBEDDING_PROVIDER == "qdrant_cloud" else (1 if low_memory_embedding() else 16)
    try:
        size = int(os.getenv("EMBEDDING_BATCH_SIZE", str(default)))
    except ValueError:
        size = default
    if size not in {1, 2, 4, 8, 16}:
        raise ValueError("EMBEDDING_BATCH_SIZE must be one of 1, 2, 4, 8, or 16.")
    return size


def embed_query(text):
    if EMBEDDING_PROVIDER == "qdrant_cloud":
        return models.Document(text=text, model=DENSE)
    if not low_memory_embedding():
        return next(iter(dense_model().query_embed(text))).tolist()
    try:
        with _dense_inference_lock:
            result = next(iter(dense_model().query_embed(text, batch_size=1))).tolist()
    finally:
        release_dense_model()
    return result


@lru_cache(maxsize=1)
def sparse_model():
    model_name=os.getenv("RETRIEVAL_SPARSE_MODEL", "hashed-bm25-compatible").strip()
    if model_name.casefold() in {"hashed-bm25-compatible","hashed_bm25_compatible"}:
        return HashedBM25Sparse()
    from fastembed import SparseTextEmbedding
    try:
        return SparseTextEmbedding(model_name=model_name,
                                   cache_dir=os.getenv("FASTEMBED_CACHE_PATH", str(DATA/"models")))
    except Exception as exc:
        LOG.warning("Sparse embedding model unavailable (%s); using deterministic BM25-compatible tokens",
                    type(exc).__name__)
        return HashedBM25Sparse()


class HashedBM25Sparse:
    """Small offline sparse encoder; Qdrant applies collection-level IDF at query time."""
    @staticmethod
    def _vector(text):
        tokens=re.findall(r"\w+",text.casefold())
        counts=Counter(tokens)
        weights=Counter()
        length_norm=0.25+0.75*math.sqrt(max(1,len(tokens))/100)
        for token,count in sorted(counts.items()):
            index=int.from_bytes(hashlib.blake2s(token.encode(),digest_size=4).digest(),"big") & 0x7fffffff
            weights[index]+=(1+math.log(count))/length_norm
        indices=sorted(weights)
        values=[weights[index] for index in indices]
        from types import SimpleNamespace
        return SimpleNamespace(indices=indices,values=values)

    def embed(self,texts):
        return (self._vector(text) for text in texts)

    def query_embed(self,text):
        return iter([self._vector(text)])


def values_list(value):
    return value.tolist() if hasattr(value,"tolist") else list(value)


@lru_cache(maxsize=1)
def ranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    name = os.getenv("RETRIEVAL_RERANKER_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
    try:
        cache_dir=os.getenv("FASTEMBED_CACHE_PATH",str(DATA/"models"))
        path=cached_model_path(name,TextCrossEncoder.list_supported_models(),cache_dir)
        options={"specific_model_path":str(path),"local_files_only":True} if path else {}
        return TextCrossEncoder(model_name=name,threads=2,cache_dir=cache_dir,**options)
    except Exception as exc:
        LOG.warning("Cross-encoder model unavailable (%s)",type(exc).__name__)
        return None


def cached_model_path(model_name,model_registry,cache_dir):
    entry=next((model for model in model_registry if model["model"].casefold()==model_name.casefold()),None)
    repo=(entry or {}).get("sources",{}).get("hf")
    if not repo:
        return None
    snapshots=Path(cache_dir)/("models--"+repo.replace("/","--"))/"snapshots"
    if not snapshots.is_dir():
        return None
    model_file=(entry or {}).get("model_file","")
    return next((folder for folder in snapshots.iterdir() if (folder/model_file).is_file()),None)


@lru_cache(maxsize=1)
def cache():
    from redis import Redis
    return Redis.from_url(os.environ["REDIS_URL"], socket_timeout=2, socket_connect_timeout=2)


def doc_filter(user_id, thread, ids):
    if not user_id or not thread or not ids:
        raise ValueError("Document ownership scope is required.")
    return models.Filter(must=[
        models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id)),
        models.FieldCondition(key="thread_id", match=models.MatchValue(value=thread)),
        models.FieldCondition(key="document_id", match=models.MatchAny(any=ids)),
    ])


@lru_cache(maxsize=1)
def ensure_collection():
    if DENSE not in EMBEDDING_DIMENSIONS:
        raise RuntimeError(f"Unsupported RETRIEVAL_DENSE_MODEL {DENSE!r}; add a tested dimension and a new collection version.")
    client = vectors()
    if not client.collection_exists(COLLECTION):
        try:
            client.create_collection(COLLECTION,
                vectors_config={"dense":models.VectorParams(
                    size=EMBEDDING_DIMENSIONS.get(DENSE,0),distance=models.Distance.COSINE)},
                sparse_vectors_config={"sparse":models.SparseVectorParams(modifier=models.Modifier.IDF)})
        except Exception:
            if not client.collection_exists(COLLECTION):
                raise
    info = client.get_collection(COLLECTION)
    if not isinstance(info.config.params.vectors, dict) or "dense" not in info.config.params.vectors:
        raise RuntimeError(f"Qdrant collection {COLLECTION!r} is a legacy dense-only collection; configure a new versioned CONTEXTIQ_COLLECTION.")
    if not info.config.params.sparse_vectors or "sparse" not in info.config.params.sparse_vectors:
        raise RuntimeError(f"Qdrant collection {COLLECTION!r} has no named sparse vector; create a versioned hybrid collection.")
    actual_size=info.config.params.vectors["dense"].size
    if actual_size!=EMBEDDING_DIMENSIONS[DENSE]:
        raise RuntimeError(f"Qdrant collection {COLLECTION!r} has {actual_size}-dimensional vectors but {DENSE!r} needs "
                           f"{EMBEDDING_DIMENSIONS[DENSE]}; set a new versioned CONTEXTIQ_COLLECTION and reindex.")
    if os.getenv("QDRANT_URL","").strip():
        indexed_fields = info.payload_schema or {}
        for field in ("user_id","thread_id","document_id"):
            if field not in indexed_fields:
                client.create_payload_index(COLLECTION, field, models.PayloadSchemaType.KEYWORD, wait=True)
    return client


def remove_vectors(user_id, thread, doc_id):
    check_owner(user_id, thread)
    client = vectors()
    for collection in (COLLECTION, LEGACY_COLLECTION):
        if client.collection_exists(collection):
            client.delete(collection, doc_filter(user_id, thread, [doc_id]), wait=True)


def index_document(doc_id):
    ingestion_started = time.perf_counter()
    parse_ms = chunk_ms = dense_prepare_ms = sparse_embed_ms = qdrant_upsert_ms = 0.0
    batch_count = total_chunks = 0
    with db() as conn:
        row = conn.execute("""UPDATE docs SET status='indexing',created=?,pages=0,chunks=0 WHERE id=? AND status='queued'
                              RETURNING thread,filename,original,created""", (time.time(),doc_id)).fetchone()
    if not row:
        return
    thread, filename, data, started = (row[name] for name in ("thread","filename","original","created"))
    user_id = None
    class IndexCancelled(Exception):
        pass

    def ensure_active():
        with db() as conn:
            active = conn.execute("SELECT status FROM docs WHERE id=?",(doc_id,)).fetchone()
        if not active or active["status"] != "indexing":
            raise IndexCancelled()

    try:
        user_id = thread_owner(thread)
        if not user_id:
            raise ValueError("Document has no verified owner.")
        # Clear leftovers from an earlier interrupted attempt before reindexing.
        remove_vectors(user_id, thread, doc_id)
        with db() as conn:
            conn.execute("DELETE FROM passages WHERE doc=?", (doc_id,))
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=160)
        client = ensure_collection()
        batch_limit = embedding_batch_size()
        batch = []
        total_pages = 0
        total_chunks = 0
        indexed_chunks = 0
        page_sections = pdf_page_sections(data, filename)

        def upsert_batch(items, offset):
            nonlocal dense_prepare_ms, sparse_embed_ms, qdrant_upsert_ms, batch_count, indexed_chunks
            ensure_active()
            batch_count += 1
            dense_started = time.perf_counter()
            embeddings = embed_passages([chunk.page_content for _, chunk in items])
            dense_prepare_ms += (time.perf_counter()-dense_started)*1000
            sparse_started = time.perf_counter()
            sparse_embeddings = sparse_model().embed([chunk.page_content for _, chunk in items])
            sparse_embed_ms += (time.perf_counter()-sparse_started)*1000
            points = [
                models.PointStruct(id=str(uuid5(UUID(doc_id), str(offset+i))),
                    vector={"dense":vec if EMBEDDING_PROVIDER == "qdrant_cloud" else values_list(vec),
                            "sparse":models.SparseVector(
                                indices=values_list(sparse.indices),values=values_list(sparse.values))},
                    payload={"user_id":user_id,"thread_id":thread,"document_id":doc_id,
                             "chunk_id":str(uuid5(UUID(doc_id),str(offset+i))),
                             "page":chunk.metadata["page"],"page_number":chunk.metadata["page"],
                             "body":chunk.page_content,"filename":filename,"source_filename":filename,
                             "section":chunk.metadata.get("section"),
                             "vector_version":VECTOR_VERSION,"embedding_model":DENSE})
                for i,((_,chunk),vec,sparse) in enumerate(zip(items,embeddings,sparse_embeddings,strict=True))]
            upsert_started = time.perf_counter()
            client.upsert(COLLECTION, points, wait=True)
            qdrant_upsert_ms += (time.perf_counter()-upsert_started)*1000
            ensure_active()
            with db() as conn:
                conn.executemany("INSERT INTO passages(body,doc,thread,page) VALUES (?,?,?,?)",
                                 [(chunk.page_content,doc_id,thread,page) for page,chunk in items])
                indexed_chunks += len(items)
                conn.execute("UPDATE docs SET pages=?,chunks=? WHERE id=? AND status='indexing'",
                             (items[-1][0],indexed_chunks,doc_id))

        page_iterator = iter(parse(data, filename))
        while True:
            page_started = time.perf_counter()
            try:
                body = next(page_iterator)
            except StopIteration:
                break
            parse_ms += (time.perf_counter()-page_started)*1000
            total_pages += 1
            ensure_active()
            page_document = Document(page_content=body, metadata={"page":total_pages,
                                      "section":page_sections.get(total_pages)})
            chunk_started = time.perf_counter()
            page_chunks = splitter.split_documents([page_document])
            chunk_ms += (time.perf_counter()-chunk_started)*1000
            for chunk in page_chunks:
                total_chunks += 1
                if total_chunks > 10000:
                    raise ValueError("Document exceeds 10,000 chunks.")
                batch.append((total_pages, chunk))
                if len(batch) >= batch_limit:
                    upsert_batch(batch, total_chunks-len(batch))
                    batch.clear()
            with db() as conn:
                conn.execute("UPDATE docs SET pages=?,chunks=? WHERE id=? AND status='indexing'",
                             (total_pages,indexed_chunks,doc_id))
        if batch:
            upsert_batch(batch, total_chunks-len(batch))
        if not total_chunks:
            raise ValueError("No readable text was found.")
        with db() as conn:
            completed = conn.execute("""UPDATE docs SET status='ready',pages=?,chunks=?,vector_version=?,embedding_model=?
                WHERE id=? AND status='indexing' AND created=?""",
                (total_pages,total_chunks,VECTOR_VERSION,DENSE,doc_id,started)).rowcount
        if not completed:
            raise IndexCancelled()
        from observability import operational
        operational("document_ingestion", duration_ms=round((time.perf_counter()-ingestion_started)*1000),
                    parse_ms=round(parse_ms), chunk_ms=round(chunk_ms),
                    dense_prepare_ms=round(dense_prepare_ms), sparse_embed_ms=round(sparse_embed_ms),
                    qdrant_upsert_ms=round(qdrant_upsert_ms), embedding_provider=EMBEDDING_PROVIDER,
                    chunk_count=total_chunks, embedding_batches=batch_count)
    except Exception as exc:
        if isinstance(exc, IndexCancelled):
            LOG.info("Document indexing cancelled")
        else:
            LOG.warning("Document indexing failed (%s)", type(exc).__name__)
        if user_id:
            try:
                remove_vectors(user_id, thread, doc_id)
            except Exception as cleanup_exc:
                LOG.warning("Partial vector cleanup failed (%s)", type(cleanup_exc).__name__)
        with db() as conn:
            conn.execute("DELETE FROM passages WHERE doc=?", (doc_id,))
            conn.execute("UPDATE docs SET pages=0,chunks=0 WHERE id=?", (doc_id,))
            if isinstance(exc, IndexCancelled):
                conn.execute("DELETE FROM docs WHERE id=? AND status='cancel_requested'",(doc_id,))
            else:
                conn.execute("UPDATE docs SET status='failed',error=? WHERE id=? AND status='indexing' AND created=?",
                             (str(exc)[:240] if isinstance(exc, ValueError) else "Indexing failed. Check the worker, model cache and vector database.",doc_id,started))
    finally:
        release_dense_model()


def recover_interrupted_indexes():
    """Recover old in-process tasks without interrupting another live web worker."""
    if os.getenv("REDIS_URL"):
        return 0
    now = time.time()
    with db() as conn:
        changed = conn.execute("""UPDATE docs SET status='failed',
            error='Indexing was interrupted by a server restart. Retry this document.'
            WHERE (status='queued' AND created<?) OR (status='indexing' AND created<?)""",
            (now-300, now-1800)).rowcount
    return changed


def search(thread, question, expanded="", *, user_id, basic=False, rerank=None,
           return_candidates=False, document_ids=None, activity=lambda _:None, diagnostics=None):
    retrieval_started=time.perf_counter()
    check_owner(user_id, thread)
    docs = rows("SELECT id,filename,vector_version,embedding_model FROM docs WHERE thread=? AND status='ready' ORDER BY id", (thread,))
    if document_ids is not None:
        allowed_ids = set(document_ids)
        docs = [document for document in docs if document["id"] in allowed_ids]
    names = {d["id"]:d["filename"] for d in docs}
    if not names:
        if diagnostics:
            diagnostics({"dense":0,"sparse":0,"rrf":0,"candidates":0,"retrieved":0,"text_fallback":0,"passage_rows":0})
        return []
    hybrid_names={d["id"]:d["filename"] for d in docs
                  if d["vector_version"]>=VECTOR_VERSION and d["embedding_model"]==DENSE}
    legacy_names={d["id"]:d["filename"] for d in docs
                  if d["vector_version"]<VECTOR_VERSION or d["embedding_model"]!=DENSE}
    config = retrieval_config()
    cache_key = "contextiq:search:v4:" + hashlib.sha256(json.dumps([user_id,thread,
        [(d["id"],d["vector_version"],d["embedding_model"]) for d in docs],question,expanded,basic,rerank,
        return_candidates,config]).encode()).hexdigest()
    if os.getenv("REDIS_URL"):
        try:
            hit = cache().get(cache_key)
            if hit:
                activity("Using cached retrieval")
                cached = json.loads(hit)
                if diagnostics:
                    counts = cached[0].get("metadata",{}).get("retrieval_counts") if cached else None
                    diagnostics(counts or {"dense":0,"sparse":0,"rrf":0,"candidates":0,"retrieved":len(cached)})
                return cached
        except Exception:
            LOG.warning("Retrieval cache unavailable")
    query = expanded or question
    activity("Searching documents")
    dense_started=time.perf_counter()
    client = ensure_collection()
    dense_query = embed_query(query) if hybrid_names else None
    dense_results=[]
    if hybrid_names:
        dense_points = client.query_points(COLLECTION,query=dense_query,using="dense",
            query_filter=doc_filter(user_id,thread,list(hybrid_names)),
            limit=config["final_k"] if basic else config["dense_k"],with_payload=True).points
        dense_results = [point_item(p,user_id,thread,hybrid_names) for p in dense_points]
        dense_results = [p for p in dense_results if p]
    legacy_dense_results=[]
    version_one_names={d["id"]:d["filename"] for d in docs if d["vector_version"]<VECTOR_VERSION}
    if version_one_names and DENSE=="BAAI/bge-small-en-v1.5" and client.collection_exists(LEGACY_COLLECTION):
        legacy_dense_results=legacy_dense(query,thread,user_id,version_one_names,
                                          config["final_k"] if basic else config["dense_k"])
    dense_ms=1000*(time.perf_counter()-dense_started)
    dense_count=len(dense_results)+len(legacy_dense_results)
    sparse_ms=0.0
    legacy_sparse_results=[]
    if basic:
        fused = sorted(dense_results+legacy_dense_results,key=lambda item:item["qdrant_score"],reverse=True)
        for rank,item in enumerate(fused,1):
            item["rrf_score"] = 1/(config["rrf_k"]+rank)
            item["dense_rank"] = rank
            item["dense_score"] = item["qdrant_score"]
    else:
        sparse_started=time.perf_counter()
        sparse_results=[]
        if hybrid_names:
            sparse_query=query if query.casefold()==question.casefold() else question+" "+query
            sparse_vector = next(iter(sparse_model().query_embed(sparse_query)))
            sparse_points = client.query_points(COLLECTION,
                query=models.SparseVector(indices=values_list(sparse_vector.indices),values=values_list(sparse_vector.values)),
                using="sparse",query_filter=doc_filter(user_id,thread,list(hybrid_names)),
                limit=config["sparse_k"],with_payload=True).points
            sparse_results = [point_item(p,user_id,thread,hybrid_names) for p in sparse_points]
            sparse_results = [p for p in sparse_results if p]
        sparse_ms=1000*(time.perf_counter()-sparse_started)
        # During collection migration, the old collection remains searchable until all retained
        # documents are reindexed. Its dense and authorized lexical legs retain the old behavior.
        legacy_sparse_results=lexical_legacy(query,thread,user_id,legacy_names,config["sparse_k"])
        fused = reciprocal_rank_fusion(dense_results,sparse_results,config["rrf_k"],
            extra_branches=[legacy_dense_results,legacy_sparse_results])
    text_fallback_results=[]
    passage_rows=0
    if not fused and names:
        # SQL retains each ready document's extracted passage text. If Qdrant
        # returns no candidates, use that authorized text index as a final
        # retrieval leg so missing or stale vector points do not hide a file.
        if postgres_enabled():
            passage_row=rows("SELECT COUNT(*) AS count FROM passages WHERE thread=? AND doc = ANY(?)",
                             (thread,list(names)))
        else:
            placeholders=",".join("?" for _ in names)
            passage_row=rows(f"SELECT COUNT(*) AS count FROM passages WHERE thread=? AND doc IN ({placeholders})",
                             (thread,*names))
        passage_rows=int(passage_row[0]["count"]) if passage_row else 0
        text_fallback_results=lexical_legacy(query,thread,user_id,names,config["sparse_k"])
        if not text_fallback_results:
            text_fallback_results=selected_text_fallback(thread,user_id,names,config["final_k"])
        if text_fallback_results:
            fused=reciprocal_rank_fusion([],[],config["rrf_k"],extra_branches=[text_fallback_results])
    sparse_count=(0 if basic else len(sparse_results)+len(legacy_sparse_results))
    rrf_count=len(fused)
    fused = fused[:config["candidates"] if not basic else config["final_k"]]
    candidate_count=len(fused)
    rerank_scores = {}
    rerank_ms=0.0
    reranking_enabled=(not basic and not return_candidates and rerank is not False
                       and (rerank is True or config["reranker"] != "none"))
    if fused and reranking_enabled:
        activity("Reranking passages")
        rerank_started=time.perf_counter()
        try:
            cross_encoder=ranker()
            if cross_encoder is None:
                raise RuntimeError("Cross-encoder unavailable")
            scores=[float(score) for score in cross_encoder.rerank(query,[item["body"] for item in fused])]
            if not all(math.isfinite(score) for score in scores):
                raise ValueError("Cross-encoder returned a non-finite relevance score")
            rerank_scores = dict(zip([item["chunk_id"] for item in fused],
                scores,strict=True))
            fused.sort(key=lambda item:rerank_scores[item["chunk_id"]],reverse=True)
            threshold = config["relevance_threshold"]
            if threshold is not None:
                fused = [item for item in fused if rerank_scores[item["chunk_id"]] >= threshold]
        except Exception as exc:
            LOG.warning("Cross-encoder reranking failed (%s); returning RRF order",type(exc).__name__)
            rerank_scores = {}
        finally:
            rerank_ms=1000*(time.perf_counter()-rerank_started)
    total_ms=1000*(time.perf_counter()-retrieval_started)
    result_limit = config["candidates"] if return_candidates and not basic else config["final_k"]
    retrieved_count=min(len(fused),result_limit)
    retrieval_counts={"dense":dense_count,"sparse":sparse_count,"rrf":rrf_count,
                      "candidates":candidate_count,"retrieved":retrieved_count,
                      "text_fallback":len(text_fallback_results),"passage_rows":passage_rows}
    result = [{"content":item["body"],"metadata":{
        "document_id":item["doc"],"chunk_id":item["chunk_id"],"source_file":item["filename"],
        "source_filename":item["filename"],"page":item["page"],"page_number":item["page"],
        "section":item.get("section"),
        "retrieval_rank":rank,"score":float(rerank_scores[item["chunk_id"]] if item["chunk_id"] in rerank_scores else item["rrf_score"]),
        "rrf_score":item["rrf_score"],"dense_rank":item.get("dense_rank"),
        "dense_score":item.get("dense_score"),"sparse_rank":item.get("sparse_rank"),
        "sparse_score":item.get("sparse_score"),"reranker_score":rerank_scores.get(item["chunk_id"]),
        "retrieval_pipeline":"hybrid_text_fallback" if text_fallback_results else
            "dense" if basic else "hybrid_reranked" if rerank_scores else "hybrid_rrf",
        "dense_latency_ms":round(dense_ms,3),"sparse_latency_ms":round(sparse_ms,3),
        "rerank_latency_ms":round(rerank_ms,3),"retrieval_latency_ms":round(total_ms,3),
        "embedding_model":DENSE,"embedding_dimension":EMBEDDING_DIMENSIONS[DENSE],
        "retrieval_counts":retrieval_counts,
        "chunk_size":1000,"chunk_overlap":160,"candidate_k":config["candidates"],
        "final_k":config["final_k"],
    }} for rank,item in enumerate(fused[:result_limit],1)]
    if diagnostics:
        diagnostics(retrieval_counts)
    if os.getenv("REDIS_URL"):
        try:
            cache().setex(cache_key, 300, json.dumps(result))
        except Exception:
            LOG.warning("Could not cache retrieval")
    return result


def rerank_contexts(query, contexts):
    """Apply the configured cross-encoder to fused candidates with an RRF fallback."""
    config = retrieval_config()
    candidates = list(contexts[:config["candidates"]])
    if not candidates:
        return []
    reranker_enabled = config["reranker"] != "none"
    if not reranker_enabled:
        return candidates[:config["final_k"]]
    started = time.perf_counter()
    try:
        cross_encoder = ranker()
        if cross_encoder is None:
            raise RuntimeError("Cross-encoder unavailable")
        scores = [float(score) for score in cross_encoder.rerank(query, [item["content"] for item in candidates])]
        if len(scores) != len(candidates) or not all(math.isfinite(score) for score in scores):
            raise ValueError("Cross-encoder returned invalid scores")
        ranked = []
        threshold = config["relevance_threshold"]
        for context, score in zip(candidates, scores, strict=True):
            if threshold is not None and score < threshold:
                continue
            meta = dict(context.get("metadata", {}))
            meta["reranker_score"] = score
            meta["score"] = score
            meta["retrieval_pipeline"] = "hybrid_reranked"
            ranked.append({"content": context["content"], "metadata": meta})
        ranked.sort(key=lambda item: item["metadata"]["reranker_score"], reverse=True)
    except Exception as exc:
        LOG.warning("Cross-encoder reranking failed (%s); returning RRF order", type(exc).__name__)
        ranked = candidates
    elapsed = round((time.perf_counter() - started) * 1000, 3)
    results = ranked[:config["final_k"]]
    for position, item in enumerate(results, 1):
        meta = item.setdefault("metadata", {})
        meta["retrieval_rank"] = position
        meta["rerank_latency_ms"] = round(float(meta.get("rerank_latency_ms", 0) or 0) + elapsed, 3)
        meta["retrieval_latency_ms"] = round(float(meta.get("retrieval_latency_ms", 0) or 0) + elapsed, 3)
    return results


def retrieval_config():
    def integer(name, default, low, high):
        try:
            value = int(os.getenv(name,default))
        except (TypeError,ValueError):
            return int(default)
        return min(high,max(low,value))
    threshold = os.getenv("RETRIEVAL_RELEVANCE_THRESHOLD","").strip()
    try:
        threshold = float(threshold) if threshold else None
    except ValueError:
        threshold = None
    if threshold is not None and not math.isfinite(threshold):
        threshold=None
    reranker = os.getenv("RETRIEVAL_RERANKER","local").strip().lower()
    if reranker not in {"local","none"}:
        reranker = "none"
    return {"candidates":integer("RETRIEVAL_CANDIDATE_K",20,1,100),
            "final_k":integer("RETRIEVAL_FINAL_K",5,1,20),
            "dense_k":integer("RETRIEVAL_DENSE_TOP_K",20,1,100),
            "sparse_k":integer("RETRIEVAL_SPARSE_TOP_K",20,1,100),
            "rrf_k":integer("RETRIEVAL_RRF_K",60,1,1000),
            "reranker":reranker,"reranker_model":os.getenv("RETRIEVAL_RERANKER_MODEL","Xenova/ms-marco-MiniLM-L-6-v2"),
            "relevance_threshold":threshold}


def point_item(point,user_id,thread,names):
    payload=point.payload or {}
    if payload.get("user_id")!=user_id or payload.get("thread_id")!=thread or payload.get("document_id") not in names:
        return None
    body=payload.get("body")
    if not isinstance(body,str) or not body:
        return None
    doc=payload["document_id"]
    return {"doc":doc,"page":int(payload.get("page_number",payload.get("page",1))),
            "body":body,"filename":payload.get("source_filename",payload.get("filename",names[doc])),
            "chunk_id":payload.get("chunk_id",str(point.id)),"section":payload.get("section"),
            "qdrant_score":float(point.score)}


def reciprocal_rank_fusion(dense,sparse,k=60,*,extra_branches=()):
    merged={}
    branches=(("dense",dense),("sparse",sparse),*(("migration",items) for items in extra_branches))
    for source,items in branches:
        for rank,item in enumerate(items,1):
            key=(item["doc"],item["page"],item["body"])
            entry=merged.setdefault(key,item.copy() | {"rrf_score":0.0})
            entry[source+"_rank"]=rank
            entry[source+"_score"]=item.get("qdrant_score")
            entry["rrf_score"] += 1/(k+rank)
    return sorted(merged.values(),key=lambda item:item["rrf_score"],reverse=True)


def legacy_dense(query,thread,user_id,names,limit):
    owners_by_filename={}
    for doc_id,filename in names.items():
        owners_by_filename.setdefault(filename,[]).append(doc_id)
    unique_names=[filename for filename,doc_ids in owners_by_filename.items() if len(doc_ids)==1]
    if not unique_names:
        return []
    filters=models.Filter(must=[
        models.FieldCondition(key="thread_id",match=models.MatchValue(value=thread)),
        models.FieldCondition(key="filename",match=models.MatchAny(any=unique_names)),
    ])
    vector=embed_query(query)
    points=vectors().query_points(LEGACY_COLLECTION,query=vector,query_filter=filters,limit=limit,
                                  with_payload=True).points
    return [item for item in (legacy_point_item(p,user_id,thread,names,owners_by_filename) for p in points) if item]


def legacy_point_item(point,user_id,thread,names,owners_by_filename=None):
    payload=point.payload or {}
    if payload.get("thread_id")!=thread:
        return None
    if payload.get("user_id") not in (None,user_id):
        return None
    doc_id=payload.get("document_id")
    filename=payload.get("source_filename",payload.get("filename"))
    if doc_id is not None and doc_id not in names:
        return None
    if doc_id is None:
        candidates=(owners_by_filename or {}).get(filename,[])
        if len(candidates)!=1:
            return None
        doc_id=candidates[0]
    if names.get(doc_id)!=filename:
        return None
    body=payload.get("body",payload.get("page_content"))
    if not isinstance(body,str) or not body:
        return None
    return {"doc":doc_id,"page":int(payload.get("page_number",payload.get("page",1))),
            "body":body,"filename":filename,"chunk_id":payload.get("chunk_id",str(point.id)),
            "section":payload.get("section"),
            "qdrant_score":float(point.score)}


def lexical_legacy(query,thread,user_id,names,limit):
    if not names:
        return []
    terms=list(dict.fromkeys(re.findall(r"\w+",query.lower())))[:48]
    if not terms:
        return []
    if postgres_enabled():
        query_terms=" | ".join("'"+term.replace("_","")+"'" for term in terms if term.strip("_"))
        found=rows("""WITH query AS (SELECT to_tsquery('simple', ?) AS terms)
            SELECT p.body,p.doc,p.page,d.filename FROM passages p JOIN docs d ON d.id=p.doc
            JOIN threads t ON t.id=d.thread CROSS JOIN query WHERE t.owner=? AND d.thread=?
            AND p.thread=d.thread AND d.status='ready' AND d.id = ANY(?)
            AND to_tsvector('simple',p.body) @@ query.terms
            ORDER BY ts_rank_cd(to_tsvector('simple',p.body),query.terms) DESC LIMIT ?""",
            (query_terms,user_id,thread,list(names),limit))
    else:
        placeholders=",".join("?" for _ in names)
        found=rows(f"""SELECT p.body,p.doc,p.page,d.filename FROM passages p JOIN docs d ON d.id=p.doc
            JOIN threads t ON t.id=d.thread WHERE passages MATCH ? AND p.thread=d.thread AND p.thread=?
            AND t.owner=? AND d.status='ready' AND d.id IN ({placeholders})
            ORDER BY bm25(passages) LIMIT ?""",
            (" OR ".join('"'+term+'"' for term in terms),thread,user_id,*names,limit))
    return [{"doc":r["doc"],"page":int(r["page"]),"body":r["body"],"filename":r["filename"],
             "chunk_id":hashlib.sha256((r["doc"]+":"+str(r["page"])+":"+r["body"]).encode()).hexdigest(),
             "qdrant_score":1/(60+rank)} for rank,r in enumerate(found,1) if r["doc"] in names]


def selected_text_fallback(thread,user_id,names,limit):
    """Return a small, owner-scoped text sample from selected ready documents."""
    if not names:
        return []
    if postgres_enabled():
        found=rows("""SELECT p.body,p.doc,p.page,d.filename FROM passages p JOIN docs d ON d.id=p.doc
            JOIN threads t ON t.id=d.thread WHERE t.owner=? AND d.thread=? AND p.thread=d.thread
            AND d.status='ready' AND d.id = ANY(?) ORDER BY p.page,d.id,p.body LIMIT ?""",
            (user_id,thread,list(names),limit))
    else:
        placeholders=",".join("?" for _ in names)
        found=rows(f"""SELECT p.body,p.doc,p.page,d.filename FROM passages p JOIN docs d ON d.id=p.doc
            JOIN threads t ON t.id=d.thread WHERE t.owner=? AND d.thread=? AND p.thread=d.thread
            AND d.status='ready' AND d.id IN ({placeholders}) ORDER BY p.page,d.id,p.body LIMIT ?""",
            (user_id,thread,*names,limit))
    return [{"doc":r["doc"],"page":int(r["page"]),"body":r["body"],"filename":r["filename"],
             "chunk_id":hashlib.sha256((r["doc"]+":"+str(r["page"])+":"+r["body"]).encode()).hexdigest(),
             "qdrant_score":1/(60+rank)} for rank,r in enumerate(found,1) if r["doc"] in names]
