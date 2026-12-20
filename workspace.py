"""Workspace ownership, document catalog, local lexical index and usage records."""
import hashlib
import os
import secrets
import sqlite3
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException, Request

DATA = Path(os.getenv("CONTEXTIQ_DATA", ".data"))
DATA.mkdir(parents=True, exist_ok=True)

def postgres_enabled():
    return bool(os.getenv("DATABASE_URL"))


@lru_cache(maxsize=2)
def workspace_pool(url):
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    # Serverless Postgres providers may close idle SSL connections while the
    # Render instance is asleep. Validate pooled connections when checked out
    # and retire idle connections before providers commonly expire them.
    return ConnectionPool(
        url,
        min_size=0,
        max_size=8,
        kwargs={"row_factory": dict_row},
        check=ConnectionPool.check_connection,
        max_idle=60,
        max_lifetime=1800,
        open=True,
    )


class PostgresWorkspace:
    """Use the workspace's parameterized SQL with psycopg placeholders."""

    def __init__(self, conn):
        self.conn = conn

    def execute(self, sql, params=()):
        return self.conn.execute(sql.replace("?", "%s"), params, prepare=False)

    def executemany(self, sql, params):
        with self.conn.cursor() as cursor:
            cursor.executemany(sql.replace("?", "%s"), params)


@contextmanager
def db():
    if url := os.getenv("DATABASE_URL"):
        with workspace_pool(url).connection() as conn:
            yield PostgresWorkspace(conn)
        return
    conn = sqlite3.connect(DATA / "workspace.sqlite", timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def initialize():
    if os.getenv("APP_ENV") == "production" and not postgres_enabled():
        raise RuntimeError("Production requires DATABASE_URL for workspace ownership and sessions.")
    with db() as conn:
        schema = """
            CREATE TABLE IF NOT EXISTS schema_migrations(version INTEGER PRIMARY KEY, applied_at REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS users(id TEXT PRIMARY KEY, name TEXT UNIQUE, password BLOB, salt BLOB);
            CREATE TABLE IF NOT EXISTS sessions(digest TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id),
                expires REAL NOT NULL);
            CREATE INDEX IF NOT EXISTS session_expiration ON sessions(expires);
            CREATE TABLE IF NOT EXISTS threads(id TEXT PRIMARY KEY, owner TEXT REFERENCES users(id), title TEXT,
                lease TEXT, lease_until REAL DEFAULT 0, created REAL);
            CREATE INDEX IF NOT EXISTS owned_threads ON threads(owner,created);
            CREATE TABLE IF NOT EXISTS docs(id TEXT PRIMARY KEY, thread TEXT REFERENCES threads(id) ON DELETE CASCADE,
                filename TEXT, status TEXT, pages INTEGER DEFAULT 0, chunks INTEGER DEFAULT 0, error TEXT,
                original BLOB, created REAL, vector_version INTEGER NOT NULL DEFAULT 1,
                embedding_model TEXT NOT NULL DEFAULT '');
            CREATE INDEX IF NOT EXISTS thread_docs ON docs(thread);
            CREATE TABLE IF NOT EXISTS usage(answer TEXT PRIMARY KEY, thread TEXT REFERENCES threads(id) ON DELETE CASCADE,
                model TEXT, latency REAL, inputs INTEGER, outputs INTEGER, cost REAL, retrieved INTEGER,
                feedback TEXT, report TEXT);
            CREATE TABLE IF NOT EXISTS limits(key TEXT PRIMARY KEY, n INTEGER, expires BIGINT);
        """
        if postgres_enabled():
            conn.execute("SELECT pg_advisory_xact_lock(854234321)")
            for statement in schema.replace(" BLOB", " BYTEA").replace(" REAL", " DOUBLE PRECISION").split(";"):
                if statement.strip():
                    conn.execute(statement)
            conn.execute("""CREATE TABLE IF NOT EXISTS passages(body TEXT NOT NULL,
                doc TEXT NOT NULL REFERENCES docs(id) ON DELETE CASCADE,
                thread TEXT NOT NULL REFERENCES threads(id) ON DELETE CASCADE, page INTEGER NOT NULL)""")
            conn.execute("CREATE INDEX IF NOT EXISTS passage_thread ON passages(thread)")
            conn.execute("ALTER TABLE docs ADD COLUMN IF NOT EXISTS vector_version INTEGER NOT NULL DEFAULT 1")
            conn.execute("ALTER TABLE docs ADD COLUMN IF NOT EXISTS embedding_model TEXT NOT NULL DEFAULT ''")
            conn.execute("UPDATE docs SET embedding_model=? WHERE vector_version>=2 AND embedding_model=''",(os.getenv("RETRIEVAL_DENSE_MODEL","BAAI/bge-small-en-v1.5").strip(),))
            conn.execute("INSERT INTO schema_migrations(version,applied_at) VALUES (?,?) ON CONFLICT(version) DO NOTHING",(1,time.time()))
        else:
            conn.executescript("PRAGMA journal_mode=WAL;" + schema +
                "CREATE VIRTUAL TABLE IF NOT EXISTS passages USING fts5(body, doc UNINDEXED, thread UNINDEXED, page UNINDEXED);")
            columns={row["name"] for row in conn.execute("PRAGMA table_info(docs)")}
            if "vector_version" not in columns:
                conn.execute("ALTER TABLE docs ADD COLUMN vector_version INTEGER NOT NULL DEFAULT 1")
            if "embedding_model" not in columns:
                conn.execute("ALTER TABLE docs ADD COLUMN embedding_model TEXT NOT NULL DEFAULT ''")
            conn.execute("UPDATE docs SET embedding_model=? WHERE vector_version>=2 AND embedding_model=''",(os.getenv("RETRIEVAL_DENSE_MODEL","BAAI/bge-small-en-v1.5").strip(),))
            conn.execute("INSERT INTO schema_migrations(version,applied_at) VALUES (?,?) ON CONFLICT(version) DO NOTHING",(1,time.time()))


def rows(sql, params=()):
    with db() as conn:
        return [dict(r) for r in conn.execute(sql, params)]


def doc_list(thread):
    expire_failed_originals(thread)
    with db() as conn:
        conn.execute("""UPDATE docs SET status='failed',error='Indexing timed out. Retry this document.'
            WHERE thread=? AND status IN ('queued','indexing') AND created<?""",(thread,time.time()-1800))
    model=os.getenv("RETRIEVAL_DENSE_MODEL","BAAI/bge-small-en-v1.5").strip()
    documents=rows("SELECT id,filename,status,pages,chunks,error,vector_version,embedding_model,"
                   "original IS NOT NULL AS original_available,LENGTH(original) AS size_bytes "
                   "FROM docs WHERE thread=? ORDER BY created", (thread,))
    for document in documents:
        document["needs_reindex"]=(document["vector_version"]<2 or document["embedding_model"]!=model)
    return documents


def expire_failed_originals(thread=None):
    """Bound retained source bytes for failed documents; ready files remain for private preview."""
    try:
        days = int(os.getenv("DOCUMENT_RETRY_RETENTION_DAYS", "7"))
    except (TypeError, ValueError):
        days = 7
    days = min(90, max(1, days))
    cutoff = time.time() - days * 86400
    with db() as conn:
        if thread:
            conn.execute("UPDATE docs SET original=NULL WHERE thread=? AND status='failed' "
                         "AND original IS NOT NULL AND created<?", (thread,cutoff))
        else:
            conn.execute("UPDATE docs SET original=NULL WHERE status='failed' "
                         "AND original IS NOT NULL AND created<?", (cutoff,))


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def token(uid):
    raw = secrets.token_urlsafe(32)
    with db() as conn:
        conn.execute("DELETE FROM sessions WHERE expires<=?", (time.time(),))
        conn.execute("INSERT INTO sessions(digest,user_id,expires) VALUES (?,?,?)",
                     (digest(raw), uid, time.time() + 12 * 3600))
    return raw


def bearer_digest(request: Request):
    scheme, _, raw = request.headers.get("Authorization", "").partition(" ")
    if scheme.lower() != "bearer" or len(raw) != 43 or not raw.isascii():
        raise HTTPException(401, "A valid personal workspace session is required.")
    return digest(raw)


def principal(request: Request):
    session = rows("SELECT user_id FROM sessions WHERE digest=? AND expires>?",
                   (bearer_digest(request), time.time()))
    if not session:
        raise HTTPException(401, "Your personal workspace session is invalid or expired.")
    return session[0]["user_id"]


def revoke_session(request: Request):
    with db() as conn:
        conn.execute("DELETE FROM sessions WHERE digest=?", (bearer_digest(request),))


def thread_owner(thread):
    owners = rows("SELECT owner FROM threads WHERE id=? AND owner IS NOT NULL", (thread,))
    return owners[0]["owner"] if owners else None


def check_owner(uid, thread):
    if not uid or uid != thread_owner(thread):
        raise HTTPException(404, "Conversation not found.")


def own_thread(thread_id: str, request: Request):
    uid = principal(request)
    check_owner(uid, thread_id)
    return uid


def limit(key, maximum, seconds=60):
    bucket = int(time.time()) // seconds
    digest = hashlib.sha256(f"{key}:{seconds}:{bucket}".encode()).hexdigest()
    with db() as conn:
        conn.execute("DELETE FROM limits WHERE expires<=?", (int(time.time()),))
        count = conn.execute("""INSERT INTO limits VALUES (?,1,?) ON CONFLICT(key)
            DO UPDATE SET n=limits.n+1 RETURNING n""", (digest, (bucket+1)*seconds)).fetchone()["n"]
    if count > maximum:
        raise HTTPException(429, "Too many requests. Try again shortly.", headers={"Retry-After": str(seconds)})


@contextmanager
def thread_lease(thread):
    claim = uuid4().hex
    with db() as conn:
        changed = conn.execute("UPDATE threads SET lease=?,lease_until=? WHERE id=? AND lease_until<?",
                               (claim, time.time()+1800, thread, time.time())).rowcount
    if not changed:
        raise HTTPException(409, "This conversation is processing another request.")
    try:
        yield
    finally:
        with db() as conn:
            conn.execute("UPDATE threads SET lease=NULL,lease_until=0 WHERE id=? AND lease=?", (thread, claim))


def password_hash(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8, p=1, maxmem=64*1024**2)
