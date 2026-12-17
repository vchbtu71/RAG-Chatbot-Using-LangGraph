import os
import sys
import tempfile
import time
import unittest
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import pymupdf
from fastapi.testclient import TestClient

import api
from langgraph_rag_backend import chatbot
from google_signin import pkce, settings as google_settings, verify_google_code
from workspace import db, digest, workspace_pool
from document_index import COLLECTION, DENSE, remove_vectors, search


class WorkspaceApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.addCleanup(chatbot.cache_clear)
        for patcher in (
            patch("workspace.DATA", root),
            patch.dict(os.environ, {"DATABASE_URL":"","CHECKPOINT_DB":str(root/"chat.db"),
                                    "EVALUATION_DB_PATH":str(root/"evaluation.db"), "REDIS_URL":"",
                                    "APP_ENV":"test","ALLOW_GUEST_SESSIONS":"true"}),
            patch("api.index_document"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        # Memory saver avoids retaining an open SQLite file handle on Windows.
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph_rag_backend import build_graph
        graph_patch = patch("api.chatbot", return_value=build_graph(InMemorySaver()))
        graph_patch.start()
        self.addCleanup(graph_patch.stop)
        self.client = TestClient(api.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.owner = self.session()
        self.visitor = self.session()
        self.thread = self.client.post("/api/threads", headers=self.owner).json()["id"]
        self.base = f"/api/threads/{self.thread}"

    def session(self):
        token = self.client.post("/api/session").json()["token"]
        return {"Authorization":"Bearer " + token}

    def test_google_settings_trim_environment_whitespace(self):
        values = {
            "GOOGLE_CLIENT_ID":"client-id.apps.googleusercontent.com\n",
            "GOOGLE_CLIENT_SECRET":"secret-value\r\n",
            "GOOGLE_REDIRECT_URI":"http://localhost:8000/api/auth/google/callback\n",
            "AUTH_FRONTEND_URL":"http://localhost:5173/\r\n",
        }
        with patch.dict(os.environ, values):
            self.assertEqual(google_settings(), (
                "client-id.apps.googleusercontent.com", "secret-value",
                "http://localhost:8000/api/auth/google/callback", "http://localhost:5173",
            ))

    def test_postgres_pool_checks_connections_and_retires_idle_entries(self):
        captured = {}
        workspace_pool.cache_clear()
        self.addCleanup(workspace_pool.cache_clear)

        class FakePool:
            @staticmethod
            def check_connection(conn):
                return None

            def __init__(self, *args, **kwargs):
                captured.update(kwargs)

        with patch("psycopg_pool.ConnectionPool", FakePool):
            workspace_pool.cache_clear()
            workspace_pool("postgresql://example.invalid/workspace")

        self.assertIs(captured["check"], FakePool.check_connection)
        options = captured
        self.assertEqual(options["min_size"], 0)
        self.assertEqual(options["max_idle"], 60)
        self.assertEqual(options["max_lifetime"], 1800)

    def test_upload_preview_and_cross_workspace_access(self):
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((60,60),"Handbook")
            body = pdf.tobytes()
        result = self.client.post(self.base+"/documents",files={"file":("policy.pdf",body,"application/pdf")},
                                  headers=self.owner)
        self.assertEqual(result.status_code,202,result.text)
        doc = result.json()["id"]
        path = self.base+f"/documents/{doc}/preview?page=1"
        self.assertEqual(self.client.get(path,headers=self.owner).headers["content-type"],"image/png")
        self.assertEqual(self.client.get(path,headers=self.visitor).status_code,404)
        self.assertEqual(self.client.get("/api/threads",headers=self.visitor).json(),[])
        self.assertEqual(self.client.delete(self.base,headers=self.visitor).status_code,404)
        for method, path in (
            ("GET",self.base), ("GET",self.base+"/documents"), ("POST",self.base+"/documents"),
            ("POST",self.base+"/pdf"), ("POST",self.base+"/messages"),
            ("POST",self.base+f"/documents/{doc}/retry"), ("DELETE",self.base+f"/documents/{doc}"),
            ("POST",self.base+"/websites"),
        ):
            self.assertEqual(self.client.request(method,path,headers=self.visitor,json={"message":"x"}).status_code,404)
        self.assertEqual(self.client.get(self.base,headers=self.owner).status_code,200)

    def test_cited_graph_turn_round_trips_through_chat_and_evaluation(self):
        evidence = [{"content":"Releases open at noon.","metadata":{"source_file":"policy.pdf","page":1}}]
        with patch("langgraph_rag_backend.search",return_value=evidence), patch(
            "langgraph_rag_backend.ask",side_effect=["documents","YES","At noon 【1】.","YES"]
        ):
            result = self.client.post(self.base+"/messages",json={"message":"When do releases open?"},
                                      headers={**self.owner,"Accept":"application/x-ndjson"})
        self.assertEqual(result.status_code,200)
        self.assertIn("Validating answer",result.text)
        self.assertIn("At noon [1].",result.text)
        history = self.client.get(self.base,headers=self.owner).json()["messages"]
        answer = history[-1]["answer_id"]
        self.assertEqual(history[-1]["sources"],evidence)
        path = f"/api/evaluation/answer/{answer}/snapshot?conversation_id={self.thread}"
        self.assertEqual(self.client.get(path,headers=self.owner).status_code,200)
        self.assertEqual(self.client.get(path,headers=self.visitor).status_code,404)
        self.assertEqual(self.client.post("/api/evaluation/run",headers=self.visitor,
                                        json={"answer_id":answer,"conversation_id":self.thread}).status_code,404)
        self.assertEqual(self.client.put(self.base+f"/feedback/{answer}",headers=self.visitor,
                                        json={"rating":"helpful"}).status_code,404)
        self.assertEqual(self.client.put(self.base+f"/feedback/{answer}",headers=self.owner,
                                        json={"rating":"helpful"}).status_code,200)
        self.assertEqual(self.client.get("/api/analytics",headers=self.owner).json()["feedback"],1)

    def test_relevance_retry_is_bounded(self):
        with patch("langgraph_rag_backend.search",return_value=[]), patch(
            "langgraph_rag_backend.ask",side_effect=["documents","first rewrite","second rewrite"]
        ) as judge, patch("langgraph_rag_backend.client",side_effect=RuntimeError("test provider unavailable")):
            response = self.client.post(self.base+"/messages",json={"message":"Where is the policy?"},
                                        headers=self.owner)
        self.assertEqual(response.status_code,200,response.text)
        self.assertIn("verify an answer", response.json()["answer"])
        # A standalone question skips LLM rewriting; empty evidence also skips LLM grading.
        self.assertEqual(judge.call_count,1)

    def test_unauthenticated_invalid_expired_and_revoked_sessions(self):
        self.assertEqual(self.client.get("/api/threads").status_code,401)
        self.assertEqual(self.client.get("/api/profile",headers={"Authorization":"Bearer "+"x"*43}).status_code,401)
        with db() as conn:
            conn.execute("UPDATE sessions SET expires=? WHERE digest=?",
                         (time.time()-1,digest(self.visitor["Authorization"].split()[1])))
        self.assertEqual(self.client.get("/api/profile",headers=self.visitor).status_code,401)
        self.assertEqual(self.client.post("/api/logout",headers=self.owner).status_code,204)
        self.assertEqual(self.client.get(self.base,headers=self.owner).status_code,401)

    def test_auth_validation_does_not_echo_submitted_credentials(self):
        for path, body, secret in (
            ("/api/login", {"name":"alice","password":"s3cret"}, "s3cret"),
            ("/api/auth/exchange", {"ticket":"short","verifier":"private-verifier"}, "private-verifier"),
        ):
            response = self.client.post(path,json=body)
            self.assertEqual(response.status_code,422)
            self.assertNotIn(secret,response.text)
            self.assertEqual(response.headers["cache-control"],"no-store")

    def test_saving_guest_account_preserves_conversation_ownership(self):
        owner = self.client.get("/api/profile",headers=self.owner).json()["id"]
        credentials = {"name":"returning-user","password":"fixture-password"}
        saved = self.client.post("/api/account",headers=self.owner,json=credentials)
        self.assertEqual(saved.status_code,200,saved.text)
        signed_in = self.client.post("/api/login",json=credentials)
        self.assertEqual(signed_in.status_code,200,signed_in.text)
        self.assertEqual(signed_in.json()["id"],owner)
        headers = {"Authorization":"Bearer "+signed_in.json()["token"]}
        self.assertEqual(self.client.get(self.base,headers=headers).status_code,200)
        self.assertEqual(self.client.get(self.base,headers=self.visitor).status_code,404)

    def test_cors_allows_only_configured_origins(self):
        origin = api.origins[0]
        headers = {"Access-Control-Request-Method":"POST","Access-Control-Request-Headers":"authorization,content-type"}
        accepted = self.client.options("/api/threads",headers={**headers,"Origin":origin})
        blocked = self.client.options("/api/threads",headers={**headers,"Origin":"https://unrelated.invalid"})
        self.assertEqual(accepted.headers["access-control-allow-origin"],origin)
        self.assertEqual(blocked.status_code,400)
        self.assertNotIn("access-control-allow-origin",blocked.headers)

    def test_google_sign_in_binds_state_nonce_and_ticket_to_browser(self):
        config = {"GOOGLE_CLIENT_ID":"client","GOOGLE_CLIENT_SECRET":"test",
                  "GOOGLE_REDIRECT_URI":"http://localhost:8000/api/auth/google/callback",
                  "AUTH_FRONTEND_URL":"http://localhost:5173"}
        verifier = "a"*43
        with patch.dict(os.environ, config):
            start = self.client.get("/api/auth/google/start",params={"challenge":pkce(verifier)},
                                    follow_redirects=False)
            oauth = parse_qs(urlsplit(start.headers["location"]).query)
            self.assertEqual(oauth["code_challenge_method"],["S256"])
            self.assertIn("HttpOnly",start.headers["set-cookie"])
            args = {"state":oauth["state"][0],"code":"example-code"}
            wrong_browser = self.client.get("/api/auth/google/callback",params=args,
                headers={"Cookie":"contextiq_oidc=wrong"},follow_redirects=False)
            self.assertIn("signin_error",wrong_browser.headers["location"])
            self.assertNotIn("set-cookie",wrong_browser.headers)
            claims = {"sub":"verified-sub","nonce":oauth["nonce"][0],"email":"test@example.com",
                      "email_verified":True,"name":"Test Account"}
            with patch("google_signin.verify_google_code",return_value=claims) as verified:
                callback = self.client.get("/api/auth/google/callback",params=args,follow_redirects=False)
                replay = self.client.get("/api/auth/google/callback",params=args,follow_redirects=False)
            verified.assert_called_once()
            self.assertIn("signin_error",replay.headers["location"])
            ticket = parse_qs(urlsplit(callback.headers["location"]).fragment)["signin_ticket"][0]
            exchange = "/api/auth/exchange"
            self.assertEqual(self.client.post(exchange,json={"ticket":ticket,"verifier":"b"*43}).status_code,401)
            good = self.client.post(exchange,json={"ticket":ticket,"verifier":verifier})
            self.assertEqual(good.status_code,200)
            self.assertEqual(self.client.post(exchange,json={"ticket":ticket,"verifier":verifier}).status_code,401)
            headers = {"Authorization":"Bearer "+good.json()["token"]}
            self.assertEqual(self.client.get("/api/profile",headers=headers).json()["name"],"Test Account")
            self.assertEqual(self.client.get("/api/threads",headers=headers).json(),[])

    def test_vector_search_and_deletion_require_full_ownership_scope(self):
        from qdrant_client import QdrantClient, models

        owner = self.client.get("/api/profile",headers=self.owner).json()["id"]
        visitor = self.client.get("/api/profile",headers=self.visitor).json()["id"]
        with db() as conn:
            conn.execute("INSERT INTO docs(id,thread,filename,status,vector_version,embedding_model) VALUES (?,?,?,'ready',2,?)",
                         ("doc",self.thread,"policy.txt",DENSE))
        vector = [1.0] + [0.0]*383
        qdrant = QdrantClient(":memory:")
        self.addCleanup(qdrant.close)
        qdrant.create_collection(COLLECTION,
            vectors_config={"dense":models.VectorParams(size=384,distance=models.Distance.COSINE)},
            sparse_vectors_config={"sparse":models.SparseVectorParams(modifier=models.Modifier.IDF)})
        metadata = {"thread_id":self.thread,"document_id":"doc","page":1,"body":"authorized"}
        qdrant.upsert(COLLECTION,[
            models.PointStruct(id=1,vector={"dense":vector,"sparse":models.SparseVector(indices=[1],values=[1.0])},payload={**metadata,"user_id":owner}),
            models.PointStruct(id=2,vector={"dense":vector,"sparse":models.SparseVector(indices=[1],values=[1.0])},payload={**metadata,"user_id":visitor,"body":"foreign"}),
            models.PointStruct(id=3,vector={"dense":vector,"sparse":models.SparseVector(indices=[1],values=[1.0])},payload={"thread":self.thread,"doc":"doc","body":"legacy"}),
        ])
        from fastapi import HTTPException
        sparse = SimpleNamespace(query_embed=lambda _:iter([SimpleNamespace(indices=[1],values=[1.0])]))
        with patch("document_index.ensure_collection",return_value=qdrant), patch("document_index.vectors",return_value=qdrant), patch(
            "document_index.dense_model",return_value=SimpleNamespace(query_embed=lambda _:iter(
                [SimpleNamespace(tolist=lambda:vector)]))
        ), patch("document_index.sparse_model",return_value=sparse):
            self.assertEqual([p["content"] for p in search(self.thread,"policy",user_id=owner,basic=True)],["authorized"])
            with self.assertRaises(HTTPException):
                search(self.thread,"policy",user_id=visitor,basic=True)
            with self.assertRaises(HTTPException):
                remove_vectors(visitor,self.thread,"doc")
            remove_vectors(owner,self.thread,"doc")
            self.assertEqual({point.id for point in qdrant.scroll(COLLECTION)[0]},{2,3})

    def test_legacy_document_reindex_is_owner_scoped(self):
        with db() as conn:
            conn.execute("INSERT INTO docs(id,thread,filename,status,original,created,vector_version) "
                         "VALUES ('legacy-doc',?,'legacy.txt','ready',?,0,1)",
                         (self.thread,b"Legacy document text."))
        path=self.base+"/documents/legacy-doc/reindex"
        self.assertEqual(self.client.post(path,headers=self.visitor).status_code,404)
        self.assertEqual(self.client.post(path,headers=self.owner).status_code,202)
        doc=self.client.get(self.base+"/documents",headers=self.owner).json()[0]
        self.assertEqual(doc["status"],"queued")

    def test_embedding_model_mismatch_can_be_reindexed(self):
        with db() as conn:
            conn.execute("INSERT INTO docs(id,thread,filename,status,original,created,vector_version,embedding_model) "
                         "VALUES ('model-doc',?,'model.txt','ready',?,0,2,'BAAI/bge-base-en-v1.5')",
                         (self.thread,b"Model migration text."))
        response=self.client.post(self.base+"/documents/model-doc/reindex",headers=self.owner)
        self.assertEqual(response.status_code,202)
        doc=next(item for item in self.client.get(self.base+"/documents",headers=self.owner).json()
                 if item["id"]=="model-doc")
        self.assertEqual(doc["status"],"queued")

    def test_google_token_verifier_checks_signature_audience_and_expiry(self):
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID
        from google.auth import crypt, jwt

        now = datetime.now(timezone.utc)
        key = rsa.generate_private_key(public_exponent=65537,key_size=2048)
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,"Local OIDC fixture")])
        cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
                .serial_number(1).not_valid_before(now-timedelta(minutes=5))
                .not_valid_after(now+timedelta(hours=1)).sign(key,hashes.SHA256()))
        signer = crypt.RSASigner.from_string(key.private_bytes(serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,serialization.NoEncryption()),key_id="fixture")
        cert_response = SimpleNamespace(status=200,data=json.dumps({
            "fixture":cert.public_bytes(serialization.Encoding.PEM).decode()}).encode())
        claims = {"iss":"https://accounts.google.com","aud":"client","sub":"fixture-sub",
                  "iat":int(now.timestamp())-1,"exp":int(now.timestamp())+300}
        with patch("google_signin.GoogleRequest",return_value=lambda *_args,**_kwargs:cert_response), patch(
            "google_signin.requests.post"
        ) as post:
            config = ("client","secret","http://localhost/callback","http://localhost")
            flow = {"verifier":"example"}
            for updates in ({},{"aud":"another-client"},{"exp":int(now.timestamp())-1}):
                post.return_value.json.return_value = {"id_token":jwt.encode(signer,claims | updates).decode()}
                if updates:
                    with self.assertRaises(ValueError):
                        verify_google_code("code",flow,config)
                else:
                    self.assertEqual(verify_google_code("code",flow,config)["sub"],"fixture-sub")
            header, payload, signature = jwt.encode(signer,claims).decode().split(".")
            invalid_signature = ("B" if signature[0] == "A" else "A") + signature[1:]
            post.return_value.json.return_value = {"id_token":".".join((header,payload,invalid_signature))}
            with self.assertRaises(ValueError):
                verify_google_code("code",flow,config)

    def test_legacy_assignment_is_explicit_and_owner_cannot_be_replaced(self):
        from langchain_core.messages import HumanMessage
        from migrate_legacy import main

        graph = api.chatbot()
        legacy = "unassigned-thread"
        graph.update_state({"configurable":{"thread_id":legacy}},
                           {"messages":[HumanMessage(content="Legacy chat")]},as_node="finish")
        owner = self.client.get("/api/profile",headers=self.owner).json()["id"]
        visitor = self.client.get("/api/profile",headers=self.visitor).json()["id"]
        path = "/api/threads/"+legacy
        with patch("migrate_legacy.chatbot",return_value=graph):
            with patch.object(sys,"argv",["migrate_legacy","--owner",owner,legacy]):
                main()
                self.assertEqual(self.client.get(path,headers=self.owner).status_code,404)
            with patch.object(sys,"argv",["migrate_legacy","--apply","--owner",owner,legacy]):
                main()
                main()
            with patch.object(sys,"argv",["migrate_legacy","--apply","--owner",visitor,legacy]):
                with self.assertRaises(SystemExit):
                    main()
        self.assertEqual(self.client.get(path,headers=self.owner).status_code,200)
        self.assertEqual(self.client.get(path,headers=self.visitor).status_code,404)
