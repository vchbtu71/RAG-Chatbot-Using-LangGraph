import os
import sys
import tempfile
import time
import unittest
import io
import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pymupdf
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from fastapi import HTTPException
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

import api
from langgraph_rag_backend import chatbot
from workspace import db, digest, workspace_pool, initialize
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

    def test_workspace_schema_version_and_conversation_survive_restart(self):
        with db() as conn:
            before = conn.execute("SELECT owner,title FROM threads WHERE id=?",(self.thread,)).fetchone()
            self.assertIsNotNone(before)
            versions = conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()
            self.assertIn(1,[row["version"] for row in versions])
        # A new app process reruns idempotent initialization against the same isolated DB.
        initialize()
        with db() as conn:
            after = conn.execute("SELECT owner,title FROM threads WHERE id=?",(self.thread,)).fetchone()
            self.assertEqual(dict(before),dict(after))
            self.assertEqual(conn.execute("SELECT COUNT(*) AS n FROM schema_migrations WHERE version=1").fetchone()["n"],1)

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

    def test_private_pdf_file_and_citation_excerpt_use_original_pages_and_owner(self):
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((60,60),"Page one evidence")
            pdf.new_page().insert_text((60,60),"Page two revenue evidence")
            pdf.set_toc([[1,"Financial results",2]])
            body = pdf.tobytes()
        with db() as conn:
            conn.execute("INSERT INTO docs(id,thread,filename,status,original,created) "
                         "VALUES ('citation-doc',?,'annual-report.pdf','ready',?,0)",(self.thread,body))
        api.evaluations.save_answer_snapshot(
            answer_id="citation-answer",conversation_id=self.thread,question="What was revenue?",
            answer="Revenue increased [1].",contexts=[api.RetrievedContext(content="Revenue increased 12%.",metadata={
                "citation_id":1,"document_id":"citation-doc","chunk_id":"stable-chunk-id",
                "source_file":"annual-report.pdf","source_filename":"annual-report.pdf",
                "page":2,"page_number":2,"section":"Financial results"})])

        file_path = self.base+"/documents/citation-doc/file"
        file_response = self.client.get(file_path,headers=self.owner)
        self.assertEqual(file_response.status_code,200)
        self.assertEqual(file_response.headers["content-type"],"application/pdf")
        self.assertIn("no-store",file_response.headers["cache-control"])
        with pymupdf.open(stream=file_response.content,filetype="pdf") as restored:
            self.assertEqual(len(restored),2)
            self.assertIn("Page two revenue",restored[1].get_text())
        self.assertEqual(self.client.get(file_path,headers=self.visitor).status_code,404)

        citation_path = self.base+"/answers/citation-answer/sources/1"
        excerpt = self.client.get(citation_path,headers=self.owner)
        self.assertEqual(excerpt.status_code,200,excerpt.text)
        self.assertEqual(excerpt.json()["chunk_id"],"stable-chunk-id")
        self.assertEqual(excerpt.json()["page_number"],2)
        self.assertEqual(excerpt.json()["section"],"Financial results")
        self.assertEqual(self.client.get(self.base+"/answers/citation-answer/sources/2",
                                         headers=self.owner).status_code,404)
        self.assertEqual(self.client.get(citation_path,headers=self.visitor).status_code,404)

        with patch("api.remove_vectors"):
            self.client.delete(self.base+"/documents/citation-doc",headers=self.owner)
        self.assertEqual(self.client.get(file_path,headers=self.owner).status_code,404)
        self.assertEqual(self.client.get(citation_path,headers=self.owner).status_code,404)

    def test_delete_during_indexing_requests_safe_cancellation(self):
        with db() as conn:
            conn.execute("INSERT INTO docs(id,thread,filename,status,original,created) "
                         "VALUES ('busy-doc',?,'busy.pdf','indexing',?,?)",(self.thread,b"fixture",time.time()))
        response=self.client.delete(self.base+"/documents/busy-doc",headers=self.owner)
        self.assertEqual(response.status_code,202,response.text)
        self.assertEqual(response.json(),{"deleted":False,"status":"cancelling"})
        with db() as conn:
            status=conn.execute("SELECT status FROM docs WHERE id='busy-doc'").fetchone()["status"]
        self.assertEqual(status,"cancel_requested")

    def test_response_analytics_are_scoped_to_the_selected_answer(self):
        for answer_id,route,status,latency,inputs,outputs,cost in (
            ("analytics-grounded","documents","verified",1234.5,210,55,0.00012345),
            ("analytics-general","general","not_applicable",2500.0,90,32,None),
            ("analytics-partial","general","not_applicable",None,12,None,None),
        ):
            api.evaluations.save_answer_snapshot(answer_id=answer_id,conversation_id=self.thread,
                question="Question",answer="Answer",contexts=[],grounding_valid=route == "documents",
                grounding_status=status,selected_route=route,retrieval_status="not_performed")
            with db() as conn:
                conn.execute("INSERT INTO usage(answer,thread,model,latency,inputs,outputs,cost,retrieved) "
                             "VALUES (?,?,?,?,?,?,?,0)",
                             (answer_id,self.thread,"test-model",latency,inputs,outputs,cost))
        api.evaluations.save_answer_snapshot(answer_id="analytics-old",conversation_id=self.thread,
            question="Old question",answer="Old response",contexts=[])

        grounded=self.client.get(self.base+"/answers/analytics-grounded/analytics",headers=self.owner)
        general=self.client.get(self.base+"/answers/analytics-general/analytics",headers=self.owner)
        partial=self.client.get(self.base+"/answers/analytics-partial/analytics",headers=self.owner).json()
        old=self.client.get(self.base+"/answers/analytics-old/analytics",headers=self.owner).json()
        self.assertEqual(grounded.status_code,200,grounded.text)
        self.assertEqual(general.status_code,200,general.text)
        self.assertEqual(grounded.json(),{"answer_id":"analytics-grounded","response_time_seconds":1.2345,
            "input_tokens":210,"output_tokens":55,"total_tokens":265,"token_usage_status":"complete",
            "estimated_cost_usd":0.00012345,"grounding_status":"verified"})
        self.assertEqual(general.json()["answer_id"],"analytics-general")
        self.assertEqual(general.json()["response_time_seconds"],2.5)
        self.assertEqual(general.json()["total_tokens"],122)
        self.assertEqual(general.json()["estimated_cost_usd"],None)
        self.assertEqual(general.json()["grounding_status"],"not_applicable")
        self.assertEqual(partial["token_usage_status"],"partial")
        self.assertEqual(partial["input_tokens"],12)
        self.assertEqual(partial["total_tokens"],12)
        self.assertIsNone(partial["estimated_cost_usd"])
        self.assertEqual(old,{"answer_id":"analytics-old","response_time_seconds":None,
            "input_tokens":None,"output_tokens":None,"total_tokens":None,
            "token_usage_status":"unavailable","estimated_cost_usd":None,
            "grounding_status":"not_available"})
        self.assertEqual(self.client.get(self.base+"/answers/analytics-grounded/analytics",
                                         headers=self.visitor).status_code,404)

    def test_response_analytics_prices_saved_provider_usage_when_cost_was_not_recorded(self):
        answer_id = "analytics-current-rate"
        model = "openai/gpt-oss-120b"
        api.evaluations.save_answer_snapshot(answer_id=answer_id,conversation_id=self.thread,
            question="Question",answer="Answer",contexts=[],selected_route="general")
        with db() as conn:
            conn.execute("INSERT INTO usage(answer,thread,model,latency,inputs,outputs,cost,retrieved) "
                         "VALUES (?,?,?,?,?,?,NULL,0)",
                         (answer_id,self.thread,model,5229.0,2649,710))
        with patch("api.model_prices", return_value={model:(0.33,0.71)}):
            response=self.client.get(self.base+f"/answers/{answer_id}/analytics",headers=self.owner)
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.json()["estimated_cost_usd"],0.00137827)

    def test_provider_generation_failure_is_not_returned_as_a_successful_fallback_answer(self):
        failed_user = HumanMessage(content="Explain this topic", id="retryable-submission")
        failed_answer = AIMessage(content="I couldn't complete that request. Please try again.",id="failed-fallback")
        graph = MagicMock()
        graph.invoke.return_value = {"messages":[failed_user,failed_answer],"error_status":"generation_failed",
                                     "termination_status":"abstained","evidence":[]}
        with patch("api.chatbot", return_value=graph):
            response=self.client.post(self.base+"/messages",headers=self.owner,
                                      json={"message":"Explain this topic","submission_id":"retryable-submission"})
        self.assertEqual(response.status_code,502,response.text)
        self.assertNotIn("answer",response.json())
        graph.update_state.assert_called_once()
        removed=graph.update_state.call_args.args[1]["messages"]
        self.assertEqual({message.id for message in removed},{"failed-fallback","retryable-submission"})
        self.assertTrue(all(type(message).__name__=="RemoveMessage" for message in removed))

    def test_pdf_upload_rejects_non_pdf_bytes_and_sanitizes_filename(self):
        response = self.client.post(self.base+"/documents",headers=self.owner,
                                    files={"file":("../<report>.pdf",b"not a pdf","application/pdf")})
        self.assertEqual(response.status_code,415)
        safe = api.sanitize_filename("..\\report:<2026>.pdf")
        self.assertEqual(safe,"report2026.pdf")

    def test_upload_size_limits_are_file_specific_and_exact(self):
        mib=1024**2
        for size in (25*mib,50*mib,99*mib,100*mib):
            with self.subTest(pdf_size=size):
                self.assertEqual(api._check_upload_size("sample.pdf",size),100*mib)
        with self.assertRaises(HTTPException) as pdf_error:
            api._check_upload_size("sample.pdf",100*mib+1)
        self.assertEqual(pdf_error.exception.status_code,413)
        self.assertIn("PDF",pdf_error.exception.detail)
        self.assertEqual(api._check_upload_size("sample.png",10*mib),10*mib)
        with self.assertRaises(HTTPException) as image_error:
            api._check_upload_size("sample.jpg",10*mib+1)
        self.assertEqual(image_error.exception.status_code,413)
        self.assertIn("Image",image_error.exception.detail)
        self.assertEqual(api._check_upload_size("notes.docx",25*mib),25*mib)
        with self.assertRaises(HTTPException):
            api._check_upload_size("notes.docx",25*mib+1)

        class OversizedMultipartFile:
            size=100*mib+1
            read_called=False
            async def seek(self,position):
                return None
            async def read(self,size):
                self.read_called=True
                raise AssertionError("Oversized multipart data must be rejected before materializing it")

        upload=OversizedMultipartFile()
        with self.assertRaises(HTTPException) as request_error:
            asyncio.run(api.read_upload(upload,"sample.pdf"))
        self.assertEqual(request_error.exception.status_code,413)
        self.assertFalse(upload.read_called)

    def test_large_pdf_upload_reader_accepts_50_and_99_mib_without_indexing(self):
        class SparsePdfUpload:
            def __init__(self,size):
                self.size=size
                self.file=tempfile.TemporaryFile()
                self.file.write(b"%PDF-1.7\n")
                self.file.truncate(size)
            async def seek(self,position):
                self.file.seek(position)
            async def read(self,size):
                return self.file.read(size)

        for size in (50*1024**2,99*1024**2):
            with self.subTest(pdf_size_mib=size//1024**2):
                upload=SparsePdfUpload(size)
                try:
                    data=asyncio.run(api.read_upload(upload,"large.pdf"))
                    self.assertEqual(len(data),size)
                    self.assertTrue(data.startswith(b"%PDF-1.7"))
                    del data
                finally:
                    upload.file.close()

    def test_normal_png_and_jpeg_uploads_pass_content_validation(self):
        for suffix,format_name in (("png","PNG"),("jpg","JPEG")):
            with self.subTest(suffix=suffix):
                buffer=io.BytesIO()
                Image.new("RGB",(40,20),"white").save(buffer,format=format_name)
                response=self.client.post(self.base+"/documents",headers=self.owner,
                    files={"file":(f"image.{suffix}",buffer.getvalue(),f"image/{suffix}")})
                self.assertEqual(response.status_code,202,response.text)

    def test_image_upload_accepts_exact_ten_mib_and_rejects_one_byte_over(self):
        target=10*1024**2
        base=io.BytesIO()
        Image.new("RGB",(40,20),"white").save(base,format="PNG")
        padding_size=target-len(base.getvalue())-len(b"padding\0")-12
        info=PngInfo()
        info.add_text("padding","x"*padding_size)
        boundary=io.BytesIO()
        Image.new("RGB",(40,20),"white").save(boundary,format="PNG",pnginfo=info)
        content=boundary.getvalue()
        self.assertEqual(len(content),target)
        accepted=self.client.post(self.base+"/documents",headers=self.owner,
            files={"file":("boundary.png",content,"image/png")})
        self.assertEqual(accepted.status_code,202,accepted.text)
        rejected=self.client.post(self.base+"/documents",headers=self.owner,
            files={"file":("over.png",content+b"x","image/png")})
        self.assertEqual(rejected.status_code,413,rejected.text)
        self.assertIn("Image",rejected.json()["detail"])

    def test_image_upload_rejects_mismatched_or_invalid_content(self):
        response=self.client.post(self.base+"/documents",headers=self.owner,
            files={"file":("image.png",b"%PDF-1.7 not an image","image/png")})
        self.assertEqual(response.status_code,415,response.text)

    def test_chat_with_processing_document_returns_retriable_before_llm_execution(self):
        with db() as conn:
            conn.execute("INSERT INTO docs(id,thread,filename,status,original,created) "
                         "VALUES ('pending-grounded',?,'pending.pdf','indexing',?,?)",
                         (self.thread,b"%PDF-1.7",time.time()))
        with patch("api.run_turn") as run_turn:
            response=self.client.post(self.base+"/messages",headers=self.owner,json={
                "message":"Explain this.","document_ids":["pending-grounded"]})
        self.assertEqual(response.status_code,409,response.text)
        self.assertEqual(response.json()["detail"]["code"],"documents_processing")
        self.assertTrue(response.json()["detail"]["retriable"])
        self.assertEqual(response.json()["detail"]["documents"][0]["document_id"],"pending-grounded")
        run_turn.assert_not_called()

    def test_chat_with_failed_document_is_actionable_and_cross_thread_ids_are_private(self):
        with db() as conn:
            conn.execute("INSERT INTO docs(id,thread,filename,status,original,created) "
                         "VALUES ('failed-grounded',?,'failed.pdf','failed',?,?)",
                         (self.thread,b"%PDF-1.7",time.time()))
        with patch("api.run_turn") as run_turn:
            failed=self.client.post(self.base+"/messages",headers=self.owner,json={
                "message":"Explain this.","document_ids":["failed-grounded"]})
        self.assertEqual(failed.status_code,409,failed.text)
        self.assertEqual(failed.json()["detail"]["code"],"documents_failed")
        self.assertIn("Retry or re-upload",failed.json()["detail"]["message"])
        run_turn.assert_not_called()

        other_thread=self.client.post("/api/threads",headers=self.visitor).json()["id"]
        with db() as conn:
            conn.execute("INSERT INTO docs(id,thread,filename,status,original,created) "
                         "VALUES ('private-other-doc',?,'private.pdf','ready',?,?)",
                         (other_thread,b"%PDF-1.7",time.time()))
        cross_thread=self.client.post(self.base+"/messages",headers=self.owner,json={
            "message":"Explain this.","document_ids":["private-other-doc"]})
        self.assertEqual(cross_thread.status_code,404,cross_thread.text)

    def test_empty_document_scope_preserves_general_chat_without_retrieval(self):
        with db() as conn:
            conn.execute("INSERT INTO docs(id,thread,filename,status,vector_version,embedding_model) "
                         "VALUES ('intentionally-deselected',?,'facts.pdf','ready',2,?)",(self.thread,DENSE))
        from langgraph_rag_backend import IntentDecision
        fake_client = unittest.mock.Mock()
        fake_client.stream.return_value = [unittest.mock.Mock(text="Cloud computing uses remote servers.")]
        with patch("langgraph_rag_backend._invoke_structured",return_value=IntentDecision(route="general")), \
                patch("langgraph_rag_backend.search") as search, patch(
                    "langgraph_rag_backend.client", return_value=fake_client):
            response=self.client.post(self.base+"/messages",headers=self.owner,json={
                "message":"Explain cloud computing.","document_ids":[]})
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.json()["selected_route"],"general")
        self.assertEqual(response.json()["selected_document_ids"],[])
        self.assertEqual(response.json()["retrieval_status"],"not_performed")
        self.assertEqual(response.json()["retrieved_chunk_count"],0)
        search.assert_not_called()

    def test_failed_document_retry_keeps_original_and_reuses_record(self):
        with db() as conn:
            conn.execute("INSERT INTO docs(id,thread,filename,status,error,original,created) "
                         "VALUES ('retry-doc',?,?,'failed',?,?,?)",
                         (self.thread,"scan.png","OCR unavailable",b"original image",time.time()))
        with patch("api.dispatch_index") as dispatch:
            response = self.client.post(self.base+"/documents/retry-doc/retry",headers=self.owner)
        self.assertEqual(response.status_code,202,response.text)
        self.assertEqual(response.json(),{"id":"retry-doc","status":"queued"})
        dispatch.assert_called_once_with("retry-doc",unittest.mock.ANY)
        with db() as conn:
            row = conn.execute("SELECT status,original,error FROM docs WHERE id='retry-doc'").fetchone()
            self.assertEqual(row["status"],"queued")
            self.assertEqual(bytes(row["original"]),b"original image")
            self.assertIsNone(row["error"])
            self.assertEqual(conn.execute("SELECT COUNT(*) AS n FROM docs WHERE thread=?",(self.thread,)).fetchone()["n"],1)
        self.assertEqual(self.client.post(self.base+"/documents/retry-doc/retry",headers=self.visitor).status_code,404)

    def test_successful_retry_finishes_ready_with_same_document(self):
        with db() as conn:
            conn.execute("INSERT INTO docs(id,thread,filename,status,error,original,created) "
                         "VALUES ('ready-retry',?,?,'failed',?,?,?)",
                         (self.thread,"notes.txt","temporary indexing failure",b"retry content",time.time()))

        def finish_index(doc_id):
            with db() as conn:
                conn.execute("UPDATE docs SET status='ready',pages=1,chunks=1,error=NULL WHERE id=?",(doc_id,))

        with patch("api.index_document",side_effect=finish_index):
            response = self.client.post(self.base+"/documents/ready-retry/retry",headers=self.owner)
        self.assertEqual(response.status_code,202,response.text)
        docs = self.client.get(self.base+"/documents",headers=self.owner).json()
        self.assertEqual(len(docs),1)
        self.assertEqual((docs[0]["id"],docs[0]["status"],docs[0]["chunks"]),("ready-retry","ready",1))

    def test_failed_document_original_expires_after_configured_retry_window(self):
        old_time = time.time() - 3 * 86400
        with db() as conn:
            conn.execute("INSERT INTO docs(id,thread,filename,status,error,original,created) "
                         "VALUES ('expired-original',?,?,'failed',?,?,?)",
                         (self.thread,"old.png","failure",b"old image",old_time))
        with patch.dict(os.environ,{"DOCUMENT_RETRY_RETENTION_DAYS":"2"}):
            documents = self.client.get(self.base+"/documents",headers=self.owner).json()
            self.assertFalse(documents[0]["original_available"])
            retry = self.client.post(self.base+"/documents/expired-original/retry",headers=self.owner)
        self.assertEqual(retry.status_code,409)
        self.assertIn("Re-upload",retry.json()["detail"])

    def test_missing_original_offers_reupload_and_reuses_document_id(self):
        with db() as conn:
            conn.execute("INSERT INTO docs(id,thread,filename,status,error,original,created) "
                         "VALUES ('missing-original',?,?,'failed',?,NULL,0)",
                         (self.thread,"old.png","original missing"))
        status = self.client.get(self.base+"/documents",headers=self.owner)
        self.assertEqual(status.json()[0]["original_available"],False)
        unavailable = self.client.post(self.base+"/documents/missing-original/retry",headers=self.owner)
        self.assertEqual(unavailable.status_code,409)
        self.assertIn("Re-upload",unavailable.json()["detail"])
        denied = self.client.post(self.base+"/documents/missing-original/reupload",headers=self.visitor,
                                  files={"file":("replacement.png",b"image","image/png")})
        self.assertEqual(denied.status_code,404)

        replacement_buffer=io.BytesIO()
        Image.new("RGB",(12,8),"white").save(replacement_buffer,format="PNG")
        replacement=replacement_buffer.getvalue()
        with patch("api.dispatch_index") as dispatch:
            accepted = self.client.post(self.base+"/documents/missing-original/reupload",headers=self.owner,
                                        files={"file":("replacement.png",replacement,"image/png")})
        self.assertEqual(accepted.status_code,202,accepted.text)
        self.assertEqual(accepted.json()["id"],"missing-original")
        dispatch.assert_called_once_with("missing-original",unittest.mock.ANY)
        with db() as conn:
            row = conn.execute("SELECT filename,status,original FROM docs WHERE id='missing-original'").fetchone()
            self.assertEqual(row["filename"],"replacement.png")
            self.assertEqual(row["status"],"queued")
            self.assertEqual(bytes(row["original"]),replacement)
            self.assertEqual(conn.execute("SELECT COUNT(*) AS n FROM docs WHERE thread=?",(self.thread,)).fetchone()["n"],1)

    def test_vector_delete_failure_is_sanitized_and_can_be_retried(self):
        with db() as conn:
            conn.execute("INSERT INTO docs(id,thread,filename,status) VALUES (?,?,?,'ready')",
                         ("delete-fixture", self.thread, "fixture.pdf"))
        with patch("api.remove_vectors", side_effect=RuntimeError("private-header-value")), self.assertLogs("api", "WARNING") as logs:
            response = self.client.delete(self.base, headers=self.owner)
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("private-header-value", response.text + " ".join(logs.output))
        documents = self.client.get(self.base + "/documents", headers=self.owner).json()
        self.assertEqual(documents[0]["status"], "failed")
        with patch("api.remove_vectors") as remove:
            response = self.client.delete(self.base, headers=self.owner)
        self.assertEqual(response.status_code, 200)
        remove.assert_called_once()

    def test_cited_graph_turn_round_trips_through_chat_and_evaluation(self):
        evidence = [{"content":"Releases open at noon.","metadata":{"source_file":"policy.pdf","page":1}}]
        with db() as conn:
            conn.execute("INSERT INTO docs(id,thread,filename,status,vector_version,embedding_model) "
                         "VALUES ('graph-doc',?,'policy.pdf','ready',2,?)",(self.thread,DENSE))
        from langgraph_rag_backend import ContextGrade, GroundingCheck, IntentDecision
        def structured(_config,schema,_instruction,_payload):
            if schema is IntentDecision:
                return IntentDecision(route="documents")
            if schema is ContextGrade:
                return ContextGrade(sufficient=True)
            if schema is GroundingCheck:
                return GroundingCheck(grounded=True,supported_citation_ids=[1])
            raise AssertionError(schema)
        with patch("langgraph_rag_backend.search",return_value=evidence), patch(
            "langgraph_rag_backend.rerank_contexts",return_value=evidence
        ), patch("langgraph_rag_backend._invoke_structured",side_effect=structured), patch(
            "langgraph_rag_backend.ask",return_value="At noon 【1】."
        ):
            result = self.client.post(self.base+"/messages",json={"message":"When do releases open?"},
                                      headers={**self.owner,"Accept":"application/x-ndjson"})
        self.assertEqual(result.status_code,200)
        self.assertIn("Validating answer and citations",result.text)
        self.assertIn('"node": "verify_grounding"',result.text)
        self.assertIn("At noon [1].",result.text)
        history = self.client.get(self.base,headers=self.owner).json()["messages"]
        answer = history[-1]["answer_id"]
        self.assertEqual(history[-1]["sources"][0]["content"],evidence[0]["content"])
        self.assertEqual(history[-1]["sources"][0]["metadata"]["source_file"],"policy.pdf")
        self.assertEqual(history[-1]["sources"][0]["metadata"]["citation_id"],1)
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

    def test_explicit_document_selection_is_retrieved_even_for_vague_question(self):
        evidence = [{"content":"The handbook focuses on incident response.",
                     "metadata":{"document_id":"selected-doc","chunk_id":"selected-chunk",
                                 "source_file":"handbook.pdf","page_number":3}}]
        with db() as conn:
            conn.execute("INSERT INTO docs(id,thread,filename,status,vector_version,embedding_model) "
                         "VALUES ('selected-doc',?,'handbook.pdf','ready',2,?)",(self.thread,DENSE))
        from langgraph_rag_backend import ContextGrade, GroundingCheck, IntentDecision

        def structured(_config,schema,_instruction,_payload):
            if schema is IntentDecision:
                # A vague question may be classified as general by the model,
                # but an explicit selected-document scope must still be honored.
                return IntentDecision(route="general")
            if schema is ContextGrade:
                return ContextGrade(sufficient=True)
            if schema is GroundingCheck:
                return GroundingCheck(grounded=True,supported_citation_ids=[1])
            raise AssertionError(schema)

        def retrieve(*_args,diagnostics=None,**_kwargs):
            if diagnostics:
                diagnostics({"dense":2,"sparse":1,"rrf":2,"candidates":2,"retrieved":2})
            return evidence

        with patch("langgraph_rag_backend.search",side_effect=retrieve), patch(
            "langgraph_rag_backend.rerank_contexts",return_value=evidence
        ), patch("langgraph_rag_backend._invoke_structured",side_effect=structured), patch(
            "langgraph_rag_backend.ask",return_value="The selected handbook covers incident response [1]."
        ):
            response = self.client.post(self.base+"/messages",headers=self.owner,json={
                "message":"What is important in this?","document_ids":["selected-doc"]})

        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(len(response.json()["sources"]),1)
        self.assertEqual(response.json()["selected_route"],"documents")
        self.assertEqual(response.json()["selected_document_ids"],["selected-doc"])
        self.assertEqual(response.json()["retrieval_status"],"retrieved")
        self.assertEqual(response.json()["retrieved_chunk_count"],1)
        self.assertEqual(response.json()["retrieval_counts"],{
            "dense":2,"sparse":1,"rrf":2,"candidates":2,"retrieved":2,
            "reranked":1,"context_candidates":1,"context_accepted":1})
        self.assertEqual(response.json()["sources"][0]["metadata"]["source_file"],"handbook.pdf")
        history = self.client.get(self.base,headers=self.owner).json()["messages"]
        self.assertEqual(len(history[-1]["sources"]),1)
        self.assertEqual(history[-1]["retrieval_status"],"retrieved")
        self.assertEqual(history[-1]["retrieval_counts"]["dense"],2)
        self.assertEqual(history[-1]["selected_document_ids"],["selected-doc"])
        self.assertEqual(history[-1]["retrieved_chunk_count"],1)
        snapshot = self.client.get(f"/api/evaluation/answer/{history[-1]['answer_id']}/snapshot",
                                   params={"conversation_id":self.thread},headers=self.owner)
        self.assertEqual(snapshot.status_code,200)
        self.assertEqual(snapshot.json()["contexts"][0]["content"],evidence[0]["content"])
        self.assertEqual(snapshot.json()["retrieval_counts"]["rrf"],2)
        self.assertEqual(snapshot.json()["retrieved_chunk_count"],1)
        self.assertEqual(self.client.get("/api/analytics",headers=self.owner).json()["passages"],1)

    def test_retrieval_failure_is_distinct_from_completed_search_with_no_matches(self):
        with db() as conn:
            conn.execute("INSERT INTO docs(id,thread,filename,status,vector_version,embedding_model) "
                         "VALUES ('failure-doc',?,'guide.pdf','ready',2,?)",(self.thread,DENSE))
        from langgraph_rag_backend import IntentDecision
        with patch("langgraph_rag_backend._invoke_structured",
                   return_value=IntentDecision(route="documents")), patch(
            "langgraph_rag_backend.search",side_effect=RuntimeError("isolated qdrant unavailable")
        ):
            response=self.client.post(self.base+"/messages",headers=self.owner,json={
                "message":"What does the guide say?","document_ids":["failure-doc"]})
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.json()["retrieval_status"],"failed")
        self.assertEqual(response.json()["retrieved_chunk_count"],0)
        history=self.client.get(self.base,headers=self.owner).json()["messages"][-1]
        self.assertEqual(history["retrieval_status"],"failed")

    def test_uploaded_pdfs_retrieve_ground_persist_evaluate_and_reload_context(self):
        import pymupdf
        from qdrant_client import QdrantClient
        import document_index
        from langgraph_rag_backend import ContextGrade, GroundingCheck, IntentDecision

        qdrant=QdrantClient(":memory:")
        self.addCleanup(qdrant.close)
        document_index.ensure_collection.cache_clear()
        self.addCleanup(document_index.ensure_collection.cache_clear)
        vector=[1.0]+[0.0]*(document_index.EMBEDDING_DIMENSIONS[document_index.DENSE]-1)
        vector_result=SimpleNamespace(tolist=lambda:vector)
        sparse_provider=document_index.HashedBM25Sparse()

        def make_pdf(lines):
            with pymupdf.open() as pdf:
                for line in lines:
                    pdf.new_page().insert_text((60,60),line)
                return pdf.tobytes()

        pdfs=[("operating-systems.pdf",make_pdf([
                  "Virtual memory gives each process an independent address space.",
                  "Demand paging loads a page only when it is accessed."])),
              ("networking.pdf",make_pdf([
                  "The network handbook recommends layered packet inspection."]))]

        with patch("document_index.vectors",return_value=qdrant), patch(
            "document_index.dense_model",return_value=SimpleNamespace(
                passage_embed=lambda texts,**_kwargs:iter([vector_result for _ in texts]),
                query_embed=lambda _text,**_kwargs:iter([vector_result]))
        ), patch("document_index.sparse_model",return_value=sparse_provider), patch(
            "api.index_document",side_effect=document_index.index_document
        ), patch.dict(os.environ,{"RETRIEVAL_RERANKER":"none"}):
            uploaded=[]
            for filename,body in pdfs:
                response=self.client.post(self.base+"/documents",headers=self.owner,
                    files={"file":(filename,body,"application/pdf")})
                self.assertEqual(response.status_code,202,response.text)
                uploaded.append(response.json()["id"])
            documents=self.client.get(self.base+"/documents",headers=self.owner).json()
            self.assertEqual({doc["id"] for doc in documents if doc["status"]=="ready"},set(uploaded))

            current_question={"value":""}
            def structured(_config,schema,_instruction,payload):
                if schema is IntentDecision:
                    current_question["value"]=payload["question"]
                    # Deliberately classify the vague selected-document case as general.
                    if payload["question"].startswith("What is important"):
                        return IntentDecision(route="general")
                    if payload["question"].startswith("What is the capital"):
                        return IntentDecision(route="general")
                    return IntentDecision(route="documents")
                if schema is ContextGrade:
                    return ContextGrade(sufficient="unanswerable" not in current_question["value"].casefold())
                if schema is GroundingCheck:
                    return GroundingCheck(grounded=True,supported_citation_ids=list(payload["citation_ids"]))
                raise AssertionError(schema)

            class GeneralClient:
                def stream(_self,*_args,**_kwargs):
                    return iter([SimpleNamespace(text="Paris is the capital of France.")])

            with patch("langgraph_rag_backend._invoke_structured",side_effect=structured), patch(
                "langgraph_rag_backend.agent_config",return_value={
                    "max_retrieval_retries":0,"max_generation_retries":0,"timeout_seconds":120}), patch(
                "langgraph_rag_backend.ask",side_effect=lambda _cfg,_instructions,payload:
                    "The selected documents contain relevant evidence [1]." if len(payload["sources"])==1
                    else "The selected documents provide evidence across both files [1] [2]."
            ), patch("langgraph_rag_backend.client",return_value=GeneralClient()):
                explicit=self.client.post(self.base+"/messages",headers=self.owner,json={
                    "message":"Where is demand paging described?","document_ids":[uploaded[0]]}).json()
                self.assertEqual(explicit["selected_route"],"documents")
                self.assertGreater(explicit["retrieved_chunk_count"],0)
                self.assertEqual(explicit["retrieval_status"],"retrieved")
                for stage in ("dense","sparse","rrf","reranked","context_candidates","context_accepted"):
                    self.assertIn(stage,explicit["retrieval_counts"])
                self.assertGreater(explicit["retrieval_counts"]["dense"],0)
                self.assertGreater(explicit["retrieval_counts"]["rrf"],0)
                self.assertGreater(explicit["retrieval_counts"]["reranked"],0)
                self.assertTrue(any("demand paging" in source["content"].casefold() for source in explicit["sources"]))

                vague=self.client.post(self.base+"/messages",headers=self.owner,json={
                    "message":"What is important in this?","document_ids":[uploaded[0]]}).json()
                self.assertEqual(vague["selected_route"],"documents")
                self.assertGreater(vague["retrieved_chunk_count"],0)

                both=self.client.post(self.base+"/messages",headers=self.owner,json={
                    "message":"Compare the selected documents.","document_ids":uploaded}).json()
                self.assertEqual(both["selected_route"],"documents")
                self.assertEqual({source["metadata"]["document_id"] for source in both["sources"]},set(uploaded))
                self.assertEqual(both["retrieved_chunk_count"],len(both["sources"]))

                general=self.client.post(self.base+"/messages",headers=self.owner,json={
                    "message":"What is the capital of France?"}).json()
                self.assertEqual(general["selected_route"],"general")
                self.assertEqual(general["grounding_status"],"not_applicable")
                self.assertEqual(general["retrieval_status"],"not_performed")
                self.assertEqual(general["retrieved_chunk_count"],0)
                self.assertEqual(general["retrieval_counts"],{})

                insufficient=self.client.post(self.base+"/messages",headers=self.owner,json={
                    "message":"Give unanswerable moon geology facts from my selected document.",
                    "document_ids":[uploaded[0]]}).json()
                self.assertEqual(insufficient["retrieval_status"],"insufficient_evidence")
                self.assertEqual(insufficient["grounding_status"],"insufficient_evidence")
                self.assertGreater(insufficient["retrieved_chunk_count"],0)
                self.assertFalse(insufficient["grounding_valid"])

                reloaded=self.client.get(self.base,headers=self.owner).json()["messages"]
                saved=next(item for item in reloaded if item.get("answer_id")==explicit["answer_id"])
                self.assertEqual(saved["retrieved_chunk_count"],explicit["retrieved_chunk_count"])
                self.assertEqual(saved["sources"],explicit["sources"])
                self.assertEqual(saved["selected_route"],"documents")

                snapshot=self.client.get(f"/api/evaluation/answer/{explicit['answer_id']}/snapshot",
                    params={"conversation_id":self.thread},headers=self.owner).json()
                self.assertEqual(snapshot["contexts"],[{"content":item["content"],"metadata":item["metadata"]}
                                                         for item in explicit["sources"]])
                self.assertEqual(snapshot["selected_document_ids"],[uploaded[0]])
                self.assertEqual(snapshot["retrieved_chunk_count"],len(snapshot["contexts"]))

                captured=[]
                async def score(_metric,inputs,**_kwargs):
                    if "retrieved_contexts" in inputs:
                        captured.append(inputs["retrieved_contexts"])
                    return 0.5,None
                with patch("evaluation.evaluation_service.score_metric",new=AsyncMock(side_effect=score)), patch(
                    "evaluation.evaluation_service.build_evaluator_models",
                    new=AsyncMock(return_value=SimpleNamespace(client=None))
                ):
                    evaluated=self.client.post("/api/evaluation/run",headers=self.owner,json={
                        "answer_id":explicit["answer_id"],"conversation_id":self.thread,
                        "reference_answer":"Demand paging is triggered on access."})
                self.assertEqual(evaluated.status_code,202,evaluated.text)
                expected_contexts=[item["content"] for item in explicit["sources"]]
                self.assertTrue(captured)
                self.assertTrue(all(contexts==expected_contexts for contexts in captured))

                user_turns_before=sum(item["role"]=="user" for item in reloaded)
                regenerated=self.client.post(self.base+"/messages",headers=self.owner,json={
                    "message":"Give unanswerable moon geology facts from my selected document.",
                    "document_ids":[uploaded[0]],"regenerate":True}).json()
                self.assertNotEqual(regenerated["answer_id"],insufficient["answer_id"])
                self.assertEqual(regenerated["retrieval_status"],"insufficient_evidence")
                self.assertEqual(regenerated["retrieved_chunk_count"],len(regenerated["sources"]))
                final_history=self.client.get(self.base,headers=self.owner).json()["messages"]
                self.assertEqual(sum(item["role"]=="user" for item in final_history),user_turns_before)
                regenerated_history=next(item for item in final_history
                                         if item.get("answer_id")==regenerated["answer_id"])
                self.assertEqual(regenerated_history["retrieved_chunk_count"],regenerated["retrieved_chunk_count"])

    def test_relevance_retry_is_bounded(self):
        from langgraph_rag_backend import IntentDecision, QueryRewrite
        with db() as conn:
            conn.execute("INSERT INTO docs(id,thread,filename,status,vector_version,embedding_model) "
                         "VALUES ('empty-graph-doc',?,'policy.pdf','ready',2,?)",(self.thread,DENSE))
        with patch("langgraph_rag_backend.search",return_value=[]) as search_mock, patch(
            "langgraph_rag_backend._invoke_structured",side_effect=[
                IntentDecision(route="documents"),
                QueryRewrite(needs_rewrite=True, standalone_query="Find policy location"),
                QueryRewrite(needs_rewrite=True, standalone_query="Policy document location"),
            ]
        ) as structured:
            response = self.client.post(self.base+"/messages",json={"message":"Where is the policy?"},
                                        headers=self.owner)
        self.assertEqual(response.status_code,200,response.text)
        self.assertIn("verify an answer", response.json()["answer"].lower())
        self.assertEqual(search_mock.call_count,3)
        self.assertEqual(structured.call_count,3)

    def test_model_rate_limit_stops_graph_without_retrying(self):
        import httpx
        from groq import RateLimitError
        upstream = httpx.Response(429, request=httpx.Request("POST", "https://example.invalid"))
        limited = RateLimitError("private provider detail", response=upstream, body=None)
        class RetryGraph:
            def __init__(self):
                self.messages=[]
                self.attempts=0
                self.inputs=[]

            def invoke(self,payload,_config):
                self.inputs.append(payload["messages"][0])
                incoming=payload["messages"][0]
                existing=next((index for index,item in enumerate(self.messages) if item.id==incoming.id),None)
                if existing is None:
                    self.messages.append(incoming)
                else:
                    self.messages[existing]=incoming
                self.attempts+=1
                if self.attempts==1:
                    raise limited
                return {"messages":[*self.messages,AIMessage(content="Answer",id="answer-after-retry")],
                        "selected_route":"general","retrieval_status":"not_performed","evidence":[],
                        "retrieval_counts":{},"grounding_valid":True,"termination_status":"completed"}

            def get_state(self,_config):
                return SimpleNamespace(values={"messages":list(self.messages)})

            def update_state(self,_config,update):
                removed={message.id for message in update["messages"]}
                self.messages=[message for message in self.messages if message.id not in removed]

        graph=RetryGraph()
        with patch("api.chatbot",return_value=graph):
            response = self.client.post(self.base+"/messages", json={
                "message":"Hello","submission_id":"retryable-provider"}, headers=self.owner)
            self.assertEqual(response.status_code,503)
            self.assertNotIn("private provider detail",response.text)
            retry=self.client.post(self.base+"/messages",json={
                "message":"Hello","submission_id":graph.inputs[0].id},headers=self.owner)
            self.assertEqual(retry.status_code,200,retry.text)
        self.assertEqual(graph.attempts,2)
        self.assertEqual([item.id for item in graph.inputs],[graph.inputs[0].id,graph.inputs[0].id])
        self.assertEqual(sum(isinstance(item,HumanMessage) for item in graph.messages),1)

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

    def test_google_oauth_routes_are_removed_and_workspace_starts_automatically(self):
        for method, path in (
            ("GET", "/api/auth/google/start"),
            ("GET", "/api/auth/google/callback"),
            ("GET", "/api/auth/options"),
            ("POST", "/api/auth/exchange"),
        ):
            self.assertEqual(self.client.request(method, path).status_code, 404)
        with db() as conn:
            tables = {row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertFalse({"google_identities", "oauth_flows", "login_tickets"} & tables)
        with patch.dict(os.environ, {"APP_ENV":"production"}, clear=True):
            self.assertTrue(api.guests_enabled())
        created = self.client.post("/api/session")
        self.assertEqual(created.status_code, 200, created.text)
        headers = {"Authorization":"Bearer "+created.json()["token"]}
        self.assertEqual(self.client.get("/api/profile",headers=headers).status_code,200)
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

    def test_legacy_assignment_is_explicit_and_owner_cannot_be_replaced(self):
        from langchain_core.messages import HumanMessage
        from migrate_legacy import main

        graph = api.chatbot()
        legacy = "unassigned-thread"
        graph.update_state({"configurable":{"thread_id":legacy}},
                           {"messages":[HumanMessage(content="Legacy chat")]},as_node="finalize_response")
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
