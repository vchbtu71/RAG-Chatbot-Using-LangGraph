"""Optional integration test against a disposable PostgreSQL database."""
import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import psycopg
import pymupdf
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from psycopg import sql
from psycopg.conninfo import make_conninfo
from qdrant_client import QdrantClient

import api
from document_index import ensure_collection
from langgraph_rag_backend import build_graph, chatbot
from migrate_legacy import main as migrate
from workspace import rows, workspace_pool


@unittest.skipUnless(os.environ.get("PHASE1_TEST_DATABASE_URL"), "requires disposable PostgreSQL")
class PostgresPhaseOneTests(unittest.TestCase):
    def test_owned_chat_and_atomic_checkpoint_import(self):
        url = os.environ["PHASE1_TEST_DATABASE_URL"]
        schema = "phase1_" + uuid4().hex
        with psycopg.connect(url, autocommit=True) as admin, tempfile.TemporaryDirectory() as temp:
            admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
            isolated_url = make_conninfo(url, options=f"-c search_path={schema}")
            try:
                self.exercise_workspace(isolated_url, Path(temp))
            finally:
                workspace_pool(isolated_url).close()
                workspace_pool.cache_clear()
                chatbot.cache_clear()
                ensure_collection.cache_clear()
                admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))

    def exercise_workspace(self, url, root):
        vector = SimpleNamespace(tolist=lambda: [1.0] + [0.0] * 383)
        encoder = SimpleNamespace(
            passage_embed=lambda passages: (vector for _ in passages),
            query_embed=lambda _: iter([vector]),
        )
        ranker = SimpleNamespace(rerank=lambda _, passages: [1] * len(passages))
        release_vector = SimpleNamespace(indices=SimpleNamespace(tolist=lambda:[1]),
                                         values=SimpleNamespace(tolist=lambda:[1.0]))
        policy_vector = SimpleNamespace(indices=SimpleNamespace(tolist=lambda:[2]),
                                        values=SimpleNamespace(tolist=lambda:[1.0]))
        sparse_encoder = SimpleNamespace(
            embed=lambda texts:(release_vector if "releases" in text.lower() else policy_vector for text in texts),
            query_embed=lambda _:iter([release_vector]))
        with patch.dict(os.environ, {"APP_ENV":"test", "ALLOW_GUEST_SESSIONS":"true",
                                     "DATABASE_URL":url,"EVALUATION_DB_PATH":str(root/"evaluation.sqlite"),
                                     "QDRANT_URL":"","REDIS_URL":""}), closing(QdrantClient(":memory:")) as qdrant, \
             patch("document_index.vectors", return_value=qdrant), \
             patch("document_index.dense_model", return_value=encoder), \
             patch("document_index.sparse_model", return_value=sparse_encoder), \
             patch("document_index.ranker", return_value=ranker), TestClient(api.app) as client:
            def guest():
                response = client.post("/api/session")
                self.assertEqual(response.status_code, 200, response.text)
                return {"Authorization": "Bearer " + response.json()["token"]}, response.json()["id"]

            owner, owner_id = guest()
            visitor, _ = guest()
            thread = client.post("/api/threads", headers=owner).json()["id"]
            path = "/api/threads/" + thread
            with pymupdf.open() as pdf:
                pdf.new_page().insert_text((60,60),"Releases open at noon.")
                pdf.new_page().insert_text((60,60),"The policy applies to all teams.")
                pdf.set_toc([[1,"Release schedule",1]])
                pdf_bytes=pdf.tobytes()
            body = {"file": ("policy.pdf", pdf_bytes, "application/pdf")}
            self.assertEqual(client.post(path+"/documents", headers=owner, files=body).status_code, 202)
            document = client.get(path+"/documents", headers=owner).json()[0]
            self.assertEqual(document["status"], "ready",document)
            from langgraph_rag_backend import ContextGrade, GroundingCheck, IntentDecision
            with patch("langgraph_rag_backend._invoke_structured", side_effect=[
                IntentDecision(route="documents"), ContextGrade(sufficient=True),
                GroundingCheck(grounded=True, supported_citation_ids=[1]),
            ]), patch("langgraph_rag_backend.ask", return_value="At noon [1]."):
                response = client.post(path+"/messages", headers=owner, json={"message":"When?"})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["sources"][0]["metadata"]["document_id"], document["id"])
            citation=response.json()["sources"][0]["metadata"]
            self.assertEqual(citation["citation_id"],1)
            self.assertTrue(citation["chunk_id"])
            self.assertEqual(citation["page_number"],1)
            self.assertEqual(client.get(path, headers=owner).json()["messages"][-1]["content"], "At noon [1].")
            self.assertEqual(client.get(path,headers=owner).json()["messages"][-1]["sources"][0]["metadata"]["chunk_id"],
                             citation["chunk_id"])
            excerpt_path=path+"/answers/"+response.json()["answer_id"]+"/sources/1"
            excerpt=client.get(excerpt_path,headers=owner)
            self.assertEqual(excerpt.status_code,200,excerpt.text)
            self.assertEqual(excerpt.json()["chunk_id"],citation["chunk_id"])
            pdf_path=path+"/documents/"+document["id"]+"/file"
            original=client.get(pdf_path,headers=owner)
            self.assertEqual(original.status_code,200,original.text)
            self.assertEqual(original.headers["content-type"],"application/pdf")
            with pymupdf.open(stream=original.content,filetype="pdf") as restored:
                self.assertEqual(len(restored),2)
                self.assertIn("Releases open at noon",restored[0].get_text())
            self.assertEqual(client.get(excerpt_path.rsplit("/",1)[0]+"/99",headers=owner).status_code,404)
            self.assertEqual(client.get(excerpt_path,headers=visitor).status_code,404)
            self.assertEqual(client.get(pdf_path,headers=visitor).status_code,404)
            self.assertEqual(client.get(path, headers=visitor).status_code, 404)
            self.assertEqual(client.delete(path, headers=visitor).status_code, 404)
            self.assertEqual(client.delete(path, headers=owner).status_code, 200)

            source = root / "legacy.sqlite"
            with closing(sqlite3.connect(source, check_same_thread=False)) as conn:
                graph = build_graph(SqliteSaver(conn))
                config = {"configurable":{"thread_id":"verified-legacy"}}
                graph.update_state(config, {"messages":[HumanMessage(content="Legacy chat")]}, as_node="finalize_response")
            arguments = ["migrate_legacy","--apply","--source-checkpoints", str(source),
                         "--pre-auth-source","--owner",owner_id,"verified-legacy"]
            original_put = PostgresSaver.put
            def fail_after_write(saver, *args, **kwargs):
                original_put(saver, *args, **kwargs)
                raise RuntimeError("simulated interrupted import")

            with patch.object(sys, "argv", arguments):
                with patch.object(PostgresSaver, "put", fail_after_write):
                    with self.assertRaisesRegex(RuntimeError, "simulated interrupted import"):
                        migrate()
                self.assertEqual(rows("SELECT id FROM threads WHERE id=?", ("verified-legacy",)), [])
                self.assertFalse(chatbot().get_state(config).values)
                migrate()
            imported = "/api/threads/verified-legacy"
            self.assertEqual(client.get(imported, headers=owner).json()["messages"][0]["content"], "Legacy chat")
            self.assertEqual(client.get(imported, headers=visitor).status_code, 404)
            self.assertEqual(client.post("/api/logout", headers=owner).status_code, 204)
            self.assertEqual(client.get("/api/profile", headers=owner).status_code, 401)
