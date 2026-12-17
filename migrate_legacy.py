"""Assign explicitly selected pre-authentication conversations to a ContextIQ workspace."""
import argparse
import sqlite3
import time
from contextlib import ExitStack, closing
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage
from langgraph_rag_backend import chatbot
from workspace import db, initialize, postgres_enabled, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list",action="store_true",help="List unassigned conversation IDs.")
    parser.add_argument("--owner",help="Workspace ID from GET /api/profile.")
    parser.add_argument("--apply",action="store_true",help="Apply the explicitly reviewed assignment.")
    parser.add_argument("--source-checkpoints",type=Path,help="Backup copy of the original SQLite checkpoint database.")
    parser.add_argument("--source-workspace",type=Path,help="Backup copy of the original workspace.sqlite.")
    parser.add_argument("--source-owner",help="Verified old workspace ID for the selected conversations.")
    parser.add_argument("--pre-auth-source",action="store_true",help="Confirm the external backup has no ownership catalog.")
    parser.add_argument("thread",nargs="*",help="Legacy conversation IDs to assign.")
    args = parser.parse_args()
    with ExitStack() as resources:
        migrate(args, parser, resources)


def migrate(args, parser, resources):
    initialize()
    graph = chatbot()
    if args.source_checkpoints and not args.source_checkpoints.is_file():
        parser.error("The source checkpoint backup does not exist.")
    if args.source_checkpoints and not postgres_enabled():
        parser.error("Importing an external checkpoint backup requires a PostgreSQL destination.")
    if args.source_checkpoints and not args.list and not args.source_workspace and not args.pre_auth_source:
        parser.error("Provide the source workspace and owner, or confirm a pre-auth backup with --pre-auth-source.")
    if args.pre_auth_source and (not args.source_checkpoints or args.source_workspace):
        parser.error("--pre-auth-source applies only to an external backup without a workspace catalog.")
    if args.source_workspace and (not args.source_workspace.is_file() or not args.source_owner or not postgres_enabled()):
        parser.error("Workspace import requires a backup, verified --source-owner and a PostgreSQL destination.")
    if args.source_workspace and not args.source_checkpoints:
        parser.error("Pass --source-checkpoints when importing from a workspace backup.")
    source_graph = graph
    if args.source_checkpoints:
        from langgraph.checkpoint.sqlite import SqliteSaver
        from langgraph_rag_backend import build_graph
        source_db = resources.enter_context(closing(sqlite3.connect(args.source_checkpoints, check_same_thread=False)))
        source_graph = build_graph(SqliteSaver(source_db))
    if args.list:
        assigned = {row["id"] for row in rows("SELECT id FROM threads")}
        for thread in sorted({item.config["configurable"]["thread_id"]
                              for item in source_graph.checkpointer.list(None)} - assigned):
            print(thread)
        return
    if not args.owner or not args.thread:
        parser.error("Provide --owner and one or more legacy conversation IDs.")
    if not rows("SELECT id FROM users WHERE id=?", (args.owner,)):
        parser.error("Workspace ID does not exist.")
    conversations = []
    originals = []
    messages = {}
    for thread in dict.fromkeys(args.thread):
        existing = rows("SELECT owner FROM threads WHERE id=?",(thread,))
        if existing:
            if existing[0]["owner"] != args.owner:
                parser.error("Conversation already belongs to another workspace.")
            print("Already assigned:",thread)
            continue
        if args.source_workspace:
            with closing(sqlite3.connect(args.source_workspace.resolve().as_uri()+"?mode=ro",uri=True)) as source:
                recorded = source.execute("SELECT owner FROM threads WHERE id=?",(thread,)).fetchone()
                if not recorded or recorded[0] != args.source_owner:
                    parser.error("The source workspace does not own "+thread)
                originals.extend(source.execute("""SELECT id,thread,filename,original FROM docs
                    WHERE thread=? AND original IS NOT NULL""",(thread,)).fetchall())
        values = source_graph.get_state({"configurable":{"thread_id":thread}}).values
        if not values.get("messages"):
            parser.error("No legacy conversation found for "+thread)
        title = next((m.text.strip()[:48] for m in values["messages"] if isinstance(m,HumanMessage)),"New chat")
        conversations.append((thread,args.owner,title,time.time()))
        messages[thread] = values["messages"]
        if args.source_checkpoints and graph.get_state({"configurable":{"thread_id":thread}}).values:
            parser.error("Destination already has a checkpoint for "+thread+". Inspect it before retrying.")
    if not args.apply:
        print(f"Dry run. {len(conversations)} conversations and {len(originals)} originals would be assigned.")
        return
    with db() as conn:
        conn.executemany("INSERT INTO threads(id,owner,title,created) VALUES (?,?,?,?)",conversations)
        conn.executemany("""INSERT INTO docs(id,thread,filename,original,status,error,created)
            VALUES (?,?,?,?,'failed','Retry to index this migrated original.',?)""",
            [(*document,time.time()) for document in originals])
        if args.source_checkpoints:
            from langgraph.checkpoint.postgres import PostgresSaver

            # Use the same PostgreSQL transaction as the ownership and original records.
            import_graph = build_graph(PostgresSaver(conn.conn))
            for thread, history in messages.items():
                import_graph.update_state({"configurable":{"thread_id":thread}},{"messages":history},as_node="finalize_response")
    print(f"Assigned {len(conversations)} conversations.")
    for thread, owner, _, _ in conversations:
        print(f"{thread} -> {owner}")


if __name__ == "__main__":
    main()
