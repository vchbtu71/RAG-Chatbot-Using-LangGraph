"""Document ingestion and retrieval. Only ready documents enter either search branch."""
import csv
import hashlib
import io
import json
import logging
import os
import re
import subprocess
import shutil
import time
import zipfile
from functools import lru_cache
from pathlib import Path
from uuid import UUID, uuid5

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient, models

from workspace import DATA, check_owner, db, postgres_enabled, rows, thread_owner

LOG = logging.getLogger(__name__)
DENSE = "BAAI/bge-small-en-v1.5"
COLLECTION = os.getenv("CONTEXTIQ_COLLECTION", "contextiq_bge_v1")
SUFFIXES = {".pdf", ".docx", ".csv", ".xlsx", ".png", ".jpeg", ".jpg", ".webp", ".txt", ".md", ".html", ".htm"}
MAX_BYTES = 25 * 1024**2


def ocr(image):
    if not shutil.which("tesseract"):
        raise ValueError("OCR needs the Tesseract executable on the worker.")
    if image.width * image.height > 30_000_000:
        raise ValueError("Image exceeds the OCR pixel limit.")
    stream = io.BytesIO()
    image.convert("RGB").save(stream, format="PNG")
    result = subprocess.run(["tesseract", "stdin", "stdout"], input=stream.getvalue(),
                            capture_output=True, check=True, timeout=60)
    return result.stdout.decode("utf-8")


def parse(data, filename):
    from PIL import Image
    ext = Path(filename).suffix.lower()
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
                    if page.rect.width * page.rect.height * 4 > 30_000_000:
                        raise ValueError("PDF page exceeds the OCR pixel limit.")
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
                    body = ocr(Image.open(io.BytesIO(pix.tobytes("png"))))
                elif hasattr(page, "find_tables"):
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


@lru_cache(maxsize=1)
def vectors():
    url = os.getenv("QDRANT_URL","").strip()
    if url:
        return QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY") or None, timeout=45)
    return QdrantClient(path=str(DATA / "qdrant"))


@lru_cache(maxsize=1)
def dense_model():
    from fastembed import TextEmbedding
    return TextEmbedding(model_name=DENSE, threads=2, cache_dir=os.getenv("FASTEMBED_CACHE_PATH", str(DATA/"models")))


@lru_cache(maxsize=1)
def ranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    return TextCrossEncoder(model_name="BAAI/bge-reranker-base", threads=2,
                            cache_dir=os.getenv("FASTEMBED_CACHE_PATH", str(DATA/"models")))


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
    client = vectors()
    if not client.collection_exists(COLLECTION):
        try:
            client.create_collection(COLLECTION, vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE))
        except Exception:
            if not client.collection_exists(COLLECTION):
                raise
    if os.getenv("QDRANT_URL","").strip():
        indexed_fields = client.get_collection(COLLECTION).payload_schema or {}
        for field in ("user_id","thread_id","document_id"):
            if field not in indexed_fields:
                client.create_payload_index(COLLECTION, field, models.PayloadSchemaType.KEYWORD, wait=True)
    return client


def remove_vectors(user_id, thread, doc_id):
    check_owner(user_id, thread)
    client = vectors()
    if client.collection_exists(COLLECTION):
        ensure_collection()
        client.delete(COLLECTION, doc_filter(user_id, thread, [doc_id]), wait=True)


def index_document(doc_id):
    with db() as conn:
        row = conn.execute("""UPDATE docs SET status='indexing',created=? WHERE id=? AND status='queued'
                              RETURNING thread,filename,original,created""", (time.time(),doc_id)).fetchone()
    if not row:
        return
    thread, filename, data, started = (row[name] for name in ("thread","filename","original","created"))
    try:
        user_id = thread_owner(thread)
        if not user_id:
            raise ValueError("Document has no verified owner.")
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=160)
        chunks = []
        total = 0
        for total, body in enumerate(parse(data, filename), 1):
            chunks.extend(splitter.split_documents([Document(page_content=body, metadata={"page":total})]))
            if len(chunks) > 10000:
                raise ValueError("Document exceeds 10,000 chunks.")
        if not chunks:
            raise ValueError("No readable text was found.")
        client = ensure_collection()
        for start in range(0, len(chunks), 64):
            batch = chunks[start:start+64]
            embeddings = dense_model().passage_embed([chunk.page_content for chunk in batch])
            points = [
                models.PointStruct(id=str(uuid5(UUID(doc_id), str(start+i))), vector=vec.tolist(),
                                   payload={"user_id":user_id, "thread_id":thread, "document_id":doc_id,
                                            "page":chunk.metadata["page"],
                                            "body":chunk.page_content, "filename":filename})
                for i, (chunk, vec) in enumerate(zip(batch, embeddings, strict=True))]
            client.upsert(COLLECTION, points, wait=True)
        with db() as conn:
            updated = conn.execute("""UPDATE docs SET status='ready',pages=?,chunks=?
                WHERE id=? AND status='indexing' AND created=?""", (total,len(chunks),doc_id,started)).rowcount
            if updated:
                conn.executemany("INSERT INTO passages(body,doc,thread,page) VALUES (?,?,?,?)",
                                 [(c.page_content, doc_id, thread, c.metadata["page"]) for c in chunks])
    except Exception as exc:
        LOG.warning("Document indexing failed (%s)", type(exc).__name__)
        with db() as conn:
            conn.execute("UPDATE docs SET status='failed',error=? WHERE id=? AND status='indexing' AND created=?",
                         (str(exc)[:240] if isinstance(exc, ValueError) else "Indexing failed. Check the worker, model cache and vector database.",doc_id,started))


def search(thread, question, expanded="", *, user_id, basic=False, activity=lambda _:None):
    check_owner(user_id, thread)
    docs = rows("SELECT id,filename FROM docs WHERE thread=? AND status='ready' ORDER BY id", (thread,))
    names = {d["id"]:d["filename"] for d in docs}
    if not names:
        return []
    cache_key = "contextiq:search:v2:" + hashlib.sha256(json.dumps([user_id,thread,list(names),question,expanded,basic]).encode()).hexdigest()
    if os.getenv("REDIS_URL"):
        try:
            hit = cache().get(cache_key)
            if hit:
                activity("Using cached retrieval")
                return json.loads(hit)
        except Exception:
            LOG.warning("Retrieval cache unavailable")
    filters = doc_filter(user_id, thread, list(names))
    query = expanded or question
    activity("Searching documents")
    vector = next(iter(dense_model().query_embed(query))).tolist()
    dense = ensure_collection().query_points(COLLECTION, query=vector, query_filter=filters,
                                   limit=5 if basic else 24, with_payload=True).points
    lists = [[p.payload | {"doc":p.payload["document_id"]} for p in dense if p.payload
              and p.payload.get("user_id")==user_id and p.payload.get("thread_id")==thread
              and p.payload.get("document_id") in names]]
    if not basic:
        terms = list(dict.fromkeys(re.findall(r"\w+", (question+" "+query).lower())))[:48]
        if terms:
            if postgres_enabled():
                lists.append(rows("""WITH query AS (SELECT to_tsquery('simple', ?) AS terms)
                    SELECT p.body,p.doc,p.page,d.filename FROM passages p JOIN docs d ON d.id=p.doc
                    JOIN threads t ON t.id=d.thread CROSS JOIN query
                    WHERE t.owner=? AND d.thread=? AND p.thread=d.thread AND d.status='ready'
                    AND to_tsvector('simple',p.body) @@ query.terms
                    ORDER BY ts_rank_cd(to_tsvector('simple',p.body),query.terms) DESC LIMIT 24""",
                    (" | ".join("'" + term.replace("_","") + "'" for term in terms if term.strip("_")),user_id,thread)))
            else:
                lists.append(rows("""SELECT p.body,p.doc,p.page,d.filename FROM passages p JOIN docs d ON d.id=p.doc
                    JOIN threads t ON t.id=d.thread WHERE passages MATCH ? AND p.thread=d.thread AND p.thread=?
                    AND t.owner=? AND d.status='ready' ORDER BY bm25(passages) LIMIT 24""",
                    (" OR ".join('"'+term+'"' for term in terms), thread,user_id)))
    candidates, scores = {}, {}
    for result in lists:
        for i, item in enumerate(result, 1):
            key = (item["doc"], int(item["page"]), item["body"])
            candidates[key] = item
            scores[key] = scores.get(key, 0) + 1/(60+i)
    order = sorted(candidates, key=scores.get, reverse=True)[:24]
    if order and not basic:
        activity("Reranking passages")
        relevance = dict(zip(order, ranker().rerank(question, [k[2] for k in order]), strict=True))
        order.sort(key=relevance.get, reverse=True)
    result = [{"content":body, "metadata":{"document_id":doc, "source_file":names[doc],
               "page":page, "score":float(relevance[(doc,page,body)]) if not basic else scores[(doc,page,body)]}}
              for doc,page,body in order[:5]]
    if os.getenv("REDIS_URL"):
        try:
            cache().setex(cache_key, 300, json.dumps(result))
        except Exception:
            LOG.warning("Could not cache retrieval")
    return result
