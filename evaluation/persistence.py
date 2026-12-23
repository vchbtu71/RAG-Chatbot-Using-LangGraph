from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from evaluation.schemas import (
    AnswerSnapshot,
    EvaluationResult,
    EvaluationRun,
    EvaluationStatus,
    RetrievedContext,
)


_ROOT = Path(__file__).resolve().parents[1]


def delete_conversation(conversation_id: str) -> None:
    initialize_evaluation_store()
    with _connection(write=True) as connection:
        connection.execute("""DELETE FROM evaluation_results WHERE evaluation_id IN
            (SELECT evaluation_id FROM evaluation_runs WHERE conversation_id=?)""", (conversation_id,))
        connection.execute("DELETE FROM evaluation_runs WHERE conversation_id=?", (conversation_id,))
        connection.execute("DELETE FROM answer_snapshots WHERE conversation_id=?", (conversation_id,))
        if connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='generation_traces'").fetchone():
            connection.execute("DELETE FROM generation_traces WHERE conversation_id=?", (conversation_id,))


def _database_path() -> Path:
    configured = os.getenv("EVALUATION_DB_PATH", "").strip()
    path = Path(configured) if configured else _ROOT / "evaluation.db"
    if not path.is_absolute():
        path = _ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(_database_path(), timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


@contextmanager
def _connection(*, write: bool = False):
    connection = _connect()
    try:
        if write:
            connection.execute("BEGIN IMMEDIATE")
        yield connection
        if connection.in_transaction:
            connection.commit()
    except Exception:
        if connection.in_transaction:
            connection.rollback()
        raise
    finally:
        connection.close()


def initialize_evaluation_store() -> None:
    """Create independent evaluation tables without touching LangGraph state."""
    with _connection() as connection:
        connection.executescript(
            """
            BEGIN IMMEDIATE;
            CREATE TABLE IF NOT EXISTS answer_snapshots (
                answer_id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                contexts_json TEXT NOT NULL,
                grounding_valid INTEGER,
                grounding_status TEXT,
                selected_route TEXT,
                selected_document_ids_json TEXT NOT NULL DEFAULT '[]',
                retrieval_status TEXT,
                retrieval_counts_json TEXT NOT NULL DEFAULT '{}',
                retrieved_chunk_count INTEGER NOT NULL DEFAULT 0,
                captured_at TEXT NOT NULL,
                UNIQUE (conversation_id, answer_id)
            );
            CREATE INDEX IF NOT EXISTS idx_answer_snapshots_conversation
                ON answer_snapshots (conversation_id, captured_at);

            CREATE TABLE IF NOT EXISTS evaluation_runs (
                evaluation_id TEXT PRIMARY KEY,
                answer_id TEXT NOT NULL,
                conversation_id TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'completed', 'failed')),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                error TEXT,
                FOREIGN KEY (conversation_id, answer_id)
                    REFERENCES answer_snapshots (conversation_id, answer_id)
            );
            CREATE INDEX IF NOT EXISTS idx_evaluation_runs_answer
                ON evaluation_runs (conversation_id, answer_id, created_at);

            CREATE TABLE IF NOT EXISTS evaluation_results (
                evaluation_id TEXT PRIMARY KEY,
                result_json TEXT NOT NULL,
                FOREIGN KEY (evaluation_id) REFERENCES evaluation_runs (evaluation_id)
            );
            COMMIT;
            """
        )
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(answer_snapshots)")}
        if "grounding_valid" not in columns:
            connection.execute("ALTER TABLE answer_snapshots ADD COLUMN grounding_valid INTEGER")
        if "grounding_status" not in columns:
            connection.execute("ALTER TABLE answer_snapshots ADD COLUMN grounding_status TEXT")
        if "selected_route" not in columns:
            connection.execute("ALTER TABLE answer_snapshots ADD COLUMN selected_route TEXT")
        if "selected_document_ids_json" not in columns:
            connection.execute("ALTER TABLE answer_snapshots ADD COLUMN selected_document_ids_json TEXT NOT NULL DEFAULT '[]'")
        if "retrieval_status" not in columns:
            connection.execute("ALTER TABLE answer_snapshots ADD COLUMN retrieval_status TEXT")
        if "retrieval_counts_json" not in columns:
            connection.execute("ALTER TABLE answer_snapshots ADD COLUMN retrieval_counts_json TEXT NOT NULL DEFAULT '{}'")
        if "retrieved_chunk_count" not in columns:
            connection.execute("ALTER TABLE answer_snapshots ADD COLUMN retrieved_chunk_count INTEGER NOT NULL DEFAULT 0")
            for row in connection.execute("SELECT answer_id,contexts_json FROM answer_snapshots"):
                try:
                    count = len(json.loads(row["contexts_json"]))
                except (TypeError, ValueError):
                    count = 0
                connection.execute("UPDATE answer_snapshots SET retrieved_chunk_count=? WHERE answer_id=?",
                                   (count,row["answer_id"]))


def save_answer_snapshot(
    *,
    answer_id: str,
    conversation_id: str,
    question: str,
    answer: str,
    contexts: list[RetrievedContext],
    grounding_valid: bool | None = None,
    grounding_status: str | None = None,
    selected_route: str | None = None,
    selected_document_ids: list[str] | None = None,
    retrieval_status: str | None = None,
    retrieval_counts: dict[str, int] | None = None,
) -> AnswerSnapshot:
    initialize_evaluation_store()
    captured_at = datetime.now(timezone.utc)
    snapshot = AnswerSnapshot(
        answer_id=answer_id,
        conversation_id=conversation_id,
        question=question,
        answer=answer,
        contexts=contexts,
        grounding_valid=grounding_valid,
        grounding_status=grounding_status,
        selected_route=selected_route,
        selected_document_ids=selected_document_ids or [],
        retrieval_status=retrieval_status,
        retrieval_counts=retrieval_counts or {},
        retrieved_chunk_count=len(contexts),
        captured_at=captured_at,
    )
    with _connection(write=True) as connection:
        connection.execute(
            """INSERT INTO answer_snapshots
               (answer_id, conversation_id, question, answer, contexts_json, grounding_valid, grounding_status,
                selected_route, selected_document_ids_json, retrieval_status, retrieval_counts_json,
                retrieved_chunk_count, captured_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                snapshot.answer_id,
                snapshot.conversation_id,
                snapshot.question,
                snapshot.answer,
                json.dumps([context.model_dump(mode="json") for context in contexts]),
                None if grounding_valid is None else int(grounding_valid),
                grounding_status,
                selected_route,
                json.dumps(selected_document_ids or []),
                retrieval_status,
                json.dumps(retrieval_counts or {}),
                len(contexts),
                captured_at.isoformat(),
            ),
        )
    return snapshot


def _snapshot_from_row(row: sqlite3.Row) -> AnswerSnapshot:
    return AnswerSnapshot(
        answer_id=row["answer_id"],
        conversation_id=row["conversation_id"],
        question=row["question"],
        answer=row["answer"],
        contexts=[RetrievedContext.model_validate(item) for item in json.loads(row["contexts_json"])],
        grounding_valid=(None if row["grounding_valid"] is None else bool(row["grounding_valid"])),
        grounding_status=row["grounding_status"],
        selected_route=row["selected_route"],
        selected_document_ids=json.loads(row["selected_document_ids_json"] or "[]"),
        retrieval_status=row["retrieval_status"],
        retrieval_counts=json.loads(row["retrieval_counts_json"] or "{}"),
        retrieved_chunk_count=int(row["retrieved_chunk_count"] or 0),
        captured_at=datetime.fromisoformat(row["captured_at"]),
    )


def get_answer_snapshot(answer_id: str, conversation_id: str) -> AnswerSnapshot | None:
    initialize_evaluation_store()
    with _connection() as connection:
        row = connection.execute(
            "SELECT * FROM answer_snapshots WHERE answer_id = ? AND conversation_id = ?",
            (answer_id, conversation_id),
        ).fetchone()
    return _snapshot_from_row(row) if row else None


def get_answer_snapshot_by_id(answer_id: str) -> AnswerSnapshot | None:
    initialize_evaluation_store()
    with _connection() as connection:
        row = connection.execute(
            "SELECT * FROM answer_snapshots WHERE answer_id = ?",
            (answer_id,),
        ).fetchone()
    return _snapshot_from_row(row) if row else None


def list_answer_snapshots(conversation_id: str) -> list[AnswerSnapshot]:
    initialize_evaluation_store()
    with _connection() as connection:
        rows = connection.execute(
            "SELECT * FROM answer_snapshots WHERE conversation_id = ? ORDER BY captured_at, rowid",
            (conversation_id,),
        ).fetchall()
    return [_snapshot_from_row(row) for row in rows]


def create_evaluation_run(answer_id: str, conversation_id: str) -> EvaluationRun:
    """Create a new pending run; prior runs for the answer remain untouched."""
    initialize_evaluation_store()
    now = datetime.now(timezone.utc)
    run = EvaluationRun(
        evaluation_id=str(uuid4()),
        answer_id=answer_id,
        conversation_id=conversation_id,
        status="pending",
        created_at=now,
        updated_at=now,
    )
    with _connection(write=True) as connection:
        connection.execute(
            """INSERT INTO evaluation_runs
               (evaluation_id, answer_id, conversation_id, status, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (run.evaluation_id, answer_id, conversation_id, run.status, now.isoformat(), now.isoformat()),
        )
    return run


def create_or_get_active_evaluation_run(
    answer_id: str,
    conversation_id: str,
) -> tuple[EvaluationRun, bool]:
    """Atomically reuse a pending/running answer evaluation instead of queuing a duplicate."""
    initialize_evaluation_store()
    with _connection(write=True) as connection:
        _expire_stale_evaluations(connection)
        row = connection.execute(
            """SELECT * FROM evaluation_runs
               WHERE answer_id = ? AND conversation_id = ? AND status IN ('pending', 'running')
               ORDER BY created_at, rowid LIMIT 1""",
            (answer_id, conversation_id),
        ).fetchone()
        if row is not None:
            return _run_from_row(row), False

        now = datetime.now(timezone.utc)
        run = EvaluationRun(
            evaluation_id=str(uuid4()),
            answer_id=answer_id,
            conversation_id=conversation_id,
            status="pending",
            created_at=now,
            updated_at=now,
        )
        connection.execute(
            """INSERT INTO evaluation_runs
               (evaluation_id, answer_id, conversation_id, status, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (run.evaluation_id, answer_id, conversation_id, run.status, now.isoformat(), now.isoformat()),
        )
        return run, True


def recover_interrupted_evaluations() -> int:
    """Fail stale in-process evaluations so a later request can start a fresh run."""
    initialize_evaluation_store()
    with _connection(write=True) as connection:
        return _expire_stale_evaluations(connection)


def _expire_stale_evaluations(connection: sqlite3.Connection) -> int:
    now = datetime.now(timezone.utc)
    pending_cutoff = (now - timedelta(minutes=2)).isoformat()
    running_cutoff = (now - timedelta(minutes=45)).isoformat()
    return connection.execute(
        """UPDATE evaluation_runs SET status='failed', updated_at=?,
           error='Evaluation was interrupted. Start a new evaluation to retry.'
           WHERE (status='pending' AND updated_at<?) OR (status='running' AND updated_at<?)""",
        (now.isoformat(), pending_cutoff, running_cutoff),
    ).rowcount


def update_evaluation_run(
    evaluation_id: str,
    status: EvaluationStatus,
    error: str | None = None,
) -> EvaluationRun | None:
    initialize_evaluation_store()
    if status != "running":
        raise ValueError("Terminal statuses must be committed with finalize_evaluation().")
    with _connection(write=True) as connection:
        row = connection.execute(
            "SELECT * FROM evaluation_runs WHERE evaluation_id = ?", (evaluation_id,)
        ).fetchone()
        if row is None:
            return None
        current_status = row["status"]
        if current_status == "running":
            return _run_from_row(row)
        if current_status != "pending":
            raise ValueError(f"Cannot transition an evaluation from {current_status} to running.")
        updated_at = datetime.now(timezone.utc)
        connection.execute(
            "UPDATE evaluation_runs SET status = 'running', updated_at = ?, error = NULL WHERE evaluation_id = ?",
            (updated_at.isoformat(), evaluation_id),
        )
        row = connection.execute(
            "SELECT * FROM evaluation_runs WHERE evaluation_id = ?", (evaluation_id,)
        ).fetchone()
    return _run_from_row(row) if row else None


def _run_from_row(row: sqlite3.Row) -> EvaluationRun:
    return EvaluationRun(
        evaluation_id=row["evaluation_id"],
        answer_id=row["answer_id"],
        conversation_id=row["conversation_id"],
        status=row["status"],
        created_at=datetime.fromisoformat(row["created_at"]),
        updated_at=datetime.fromisoformat(row["updated_at"]),
        error=row["error"],
    )


def list_evaluation_runs(answer_id: str, conversation_id: str) -> list[EvaluationRun]:
    initialize_evaluation_store()
    with _connection() as connection:
        rows = connection.execute(
            """SELECT * FROM evaluation_runs
               WHERE answer_id = ? AND conversation_id = ? ORDER BY created_at, rowid""",
            (answer_id, conversation_id),
        ).fetchall()
    return [_run_from_row(row) for row in rows]


def get_evaluation_run(evaluation_id: str) -> EvaluationRun | None:
    initialize_evaluation_store()
    with _connection() as connection:
        row = connection.execute(
            "SELECT * FROM evaluation_runs WHERE evaluation_id = ?",
            (evaluation_id,),
        ).fetchone()
    return _run_from_row(row) if row else None


def list_evaluation_runs_for_answer(answer_id: str) -> list[EvaluationRun]:
    initialize_evaluation_store()
    with _connection() as connection:
        rows = connection.execute(
            "SELECT * FROM evaluation_runs WHERE answer_id = ? ORDER BY created_at, rowid",
            (answer_id,),
        ).fetchall()
    return [_run_from_row(row) for row in rows]


def list_evaluation_runs_for_conversation(conversation_id: str) -> list[EvaluationRun]:
    initialize_evaluation_store()
    with _connection() as connection:
        rows = connection.execute(
            """SELECT * FROM evaluation_runs WHERE conversation_id = ?
               ORDER BY created_at, rowid""",
            (conversation_id,),
        ).fetchall()
    return [_run_from_row(row) for row in rows]


def _insert_evaluation_result(connection: sqlite3.Connection, result: EvaluationResult) -> None:
    run = connection.execute(
        "SELECT answer_id, conversation_id FROM evaluation_runs WHERE evaluation_id = ?",
        (result.evaluation_id,),
    ).fetchone()
    if run is None:
        raise ValueError("Cannot save a result for an unknown evaluation run.")
    if run["answer_id"] != result.answer_id or run["conversation_id"] != result.conversation_id:
        raise ValueError("Evaluation result IDs do not match the stored run.")
    connection.execute(
        "INSERT INTO evaluation_results (evaluation_id, result_json) VALUES (?, ?)",
        (result.evaluation_id, result.model_dump_json()),
    )


def save_evaluation_result(result: EvaluationResult) -> None:
    """Persist result and terminal status atomically; existing results are immutable."""
    finalize_evaluation(result)


def finalize_evaluation(result: EvaluationResult) -> EvaluationRun:
    """Atomically insert immutable result data and transition the run to terminal status."""
    if result.status not in {"completed", "failed"}:
        raise ValueError("An evaluation can only be finalized as completed or failed.")
    initialize_evaluation_store()
    with _connection(write=True) as connection:
        row = connection.execute(
            "SELECT * FROM evaluation_runs WHERE evaluation_id = ?",
            (result.evaluation_id,),
        ).fetchone()
        if row is None:
            raise ValueError("Cannot finalize an unknown evaluation run.")
        if row["answer_id"] != result.answer_id or row["conversation_id"] != result.conversation_id:
            raise ValueError("Evaluation result IDs do not match the stored run.")
        if row["status"] not in {"pending", "running"}:
            raise ValueError(f"Cannot finalize an evaluation in state {row['status']}.")

        _insert_evaluation_result(connection, result)
        connection.execute(
            """UPDATE evaluation_runs
               SET status = ?, updated_at = ?, error = ?
               WHERE evaluation_id = ? AND status IN ('pending', 'running')""",
            (result.status, result.updated_at.isoformat(), result.error, result.evaluation_id),
        )
        updated = connection.execute(
            "SELECT * FROM evaluation_runs WHERE evaluation_id = ?",
            (result.evaluation_id,),
        ).fetchone()
    return _run_from_row(updated)


def get_evaluation_result(evaluation_id: str) -> EvaluationResult | None:
    initialize_evaluation_store()
    with _connection() as connection:
        row = connection.execute(
            "SELECT result_json FROM evaluation_results WHERE evaluation_id = ?",
            (evaluation_id,),
        ).fetchone()
    return EvaluationResult.model_validate_json(row["result_json"]) if row else None


def save_generation_trace(answer_id, conversation_id, trace_id):
    # Correlation is supplementary and must never prevent a successful answer.
    try:
        with _connection(write=True) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS generation_traces(answer_id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, trace_id TEXT NOT NULL)")
            conn.execute("INSERT OR REPLACE INTO generation_traces VALUES (?,?,?)", (answer_id, conversation_id, trace_id))
    except Exception:
        pass


def generation_trace(answer_id, conversation_id):
    try:
        with _connection() as conn:
            row = conn.execute("SELECT trace_id FROM generation_traces WHERE answer_id=? AND conversation_id=?", (answer_id, conversation_id)).fetchone()
            return row["trace_id"] if row else None
    except Exception:
        return None
