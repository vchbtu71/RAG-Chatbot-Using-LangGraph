import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage
from qdrant_client import QdrantClient, models

import document_index
from document_index import reciprocal_rank_fusion, search
from langgraph_rag_backend import IntentDecision, QueryRewrite, classify_intent, rewrite_query
from workspace import db, initialize, rows


class VectorConfigurationTests(unittest.TestCase):
    def test_qdrant_cloud_inference_keeps_dense_model_off_the_app_worker(self):
        cloud_document = document_index.models.Document(text="passage", model="sentence-transformers/all-minilm-l6-v2")
        with patch("document_index.EMBEDDING_PROVIDER", "qdrant_cloud"), \
             patch("document_index.DENSE", "sentence-transformers/all-minilm-l6-v2"), \
             patch("document_index.dense_model", side_effect=AssertionError("must not load FastEmbed")):
            passages = document_index.embed_passages(["passage"])
            query = document_index.embed_query("question")
        self.assertEqual(passages[0], cloud_document)
        self.assertIsInstance(query, document_index.models.Document)
        self.assertEqual(query.model, "sentence-transformers/all-minilm-l6-v2")

    def test_cloud_mode_skips_build_time_local_model_prefetch(self):
        with patch("document_index.EMBEDDING_PROVIDER", "qdrant_cloud"), \
             patch("document_index._load_dense_model", side_effect=AssertionError("should not download weights")):
            document_index.prefetch_dense_model()

    def test_low_memory_inference_keeps_the_configured_model_and_bounds_batches(self):
        from unittest.mock import Mock

        vector = SimpleNamespace(tolist=lambda: [1.0])
        model = SimpleNamespace(passage_embed=Mock(return_value=iter([vector])),
                                query_embed=Mock(return_value=iter([vector])))
        with patch.dict(os.environ, {"EMBEDDING_LOW_MEMORY":"true"}), patch(
            "document_index.dense_model", return_value=model
        ):
            self.assertEqual(document_index.embed_passages(["passage"]), [vector])
            self.assertEqual(document_index.embed_query("question"), [1.0])
        model.passage_embed.assert_called_once_with(["passage"], batch_size=1)
        model.query_embed.assert_called_once_with("question", batch_size=1)

    def test_prefetch_uses_lazy_load_without_changing_embedding_model(self):
        with patch.dict(os.environ, {"EMBEDDING_LOW_MEMORY":"true"}), patch(
            "fastembed.TextEmbedding"
        ) as text_embedding:
            text_embedding.list_supported_models.return_value = []
            document_index.prefetch_dense_model()
        self.assertEqual(text_embedding.call_args.kwargs["model_name"], document_index.DENSE)
        self.assertEqual(text_embedding.call_args.kwargs["threads"], 1)
        self.assertTrue(text_embedding.call_args.kwargs["lazy_load"])
        self.assertFalse(text_embedding.call_args.kwargs["enable_cpu_mem_arena"])

    def test_cloud_key_is_trimmed_before_it_becomes_a_request_header(self):
        document_index.vectors.cache_clear()
        self.addCleanup(document_index.vectors.cache_clear)
        with patch.dict(os.environ, {"QDRANT_URL":" https://example.invalid:6333 ",
                                     "QDRANT_API_KEY":" fixture-key\r\n"}), patch("document_index.QdrantClient") as client:
            document_index.vectors()
        client.assert_called_once_with(url="https://example.invalid:6333", api_key="fixture-key", timeout=45)


class AdvancedRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.data_patch=patch("workspace.DATA",self.root)
        self.data_patch.start()
        self.addCleanup(self.data_patch.stop)
        self.env_patch=patch.dict(os.environ,{"DATABASE_URL":"","REDIS_URL":"","APP_ENV":"test",
            "CONTEXTIQ_DATA":str(self.root),"RETRIEVAL_RERANKER":"local"})
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)
        initialize()
        with db() as conn:
            conn.execute("INSERT INTO users(id) VALUES ('owner')")
            conn.execute("INSERT INTO users(id) VALUES ('visitor')")
            conn.execute("INSERT INTO threads(id,owner,title,created) VALUES ('thread','owner','test',0)")
            for doc,name in (("doc1","exact.pdf"),("doc2","semantic.pdf")):
                conn.execute("INSERT INTO docs(id,thread,filename,status,vector_version,embedding_model) "
                             "VALUES (?,'thread',?,'ready',2,?)",(doc,name,document_index.DENSE))
        self.qdrant=QdrantClient(":memory:")
        self.addCleanup(self.qdrant.close)
        self.addCleanup(document_index.ensure_collection.cache_clear)
        document_index.ensure_collection.cache_clear()
        vector=[1.0]+[0.0]*383
        payload=lambda doc,body,chunk:{"user_id":"owner","thread_id":"thread","document_id":doc,
            "chunk_id":chunk,"page":2,"page_number":2,"filename":doc+".pdf",
            "source_filename":doc+".pdf","body":body,"vector_version":2}
        self.qdrant.create_collection(document_index.COLLECTION,
            vectors_config={"dense":models.VectorParams(size=384,distance=models.Distance.COSINE)},
            sparse_vectors_config={"sparse":models.SparseVectorParams(modifier=models.Modifier.IDF)})
        self.qdrant.upsert(document_index.COLLECTION,[
            models.PointStruct(id=1,vector={"dense":vector,"sparse":models.SparseVector(indices=[7],values=[1.0])},
                payload=payload("doc1","The policy code is ULTRA-UNIQUE-731.","chunk-exact")),
            models.PointStruct(id=2,vector={"dense":vector,"sparse":models.SparseVector(indices=[8],values=[1.0])},
                payload=payload("doc2","The policy identifies a distinctive alpha release code.","chunk-semantic")),
            models.PointStruct(id=3,vector={"dense":vector,"sparse":models.SparseVector(indices=[7],values=[1.0])},
                payload=payload("doc1","Foreign owner's ULTRA-UNIQUE-731.","chunk-foreign") | {"user_id":"visitor"}),
        ],wait=True)

        class Vector:
            def tolist(_self):
                return vector

        class Sparse:
            def query_embed(_self,text):
                return iter([SimpleNamespace(indices=[7 if "ultra-unique-731" in text.lower() else 9],
                                             values=[1.0])])

        self.patches=[patch("document_index.vectors",return_value=self.qdrant),
            patch("document_index.dense_model",return_value=SimpleNamespace(query_embed=lambda _:iter([Vector()]))),
            patch("document_index.sparse_model",return_value=Sparse()),
            patch("document_index.ranker",return_value=SimpleNamespace(rerank=lambda _q,passages:[0.2]*len(passages)))]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)

    def test_exact_keyword_and_semantic_baseline_are_authorized_and_cited(self):
        stage_counts={}
        exact=search("thread","ULTRA-UNIQUE-731",user_id="owner",diagnostics=stage_counts.update)
        self.assertTrue(exact)
        self.assertEqual(exact[0]["metadata"]["document_id"],"doc1")
        self.assertEqual(exact[0]["metadata"]["chunk_id"],"chunk-exact")
        self.assertEqual(exact[0]["metadata"]["page_number"],2)
        self.assertEqual(exact[0]["metadata"]["retrieval_pipeline"],"hybrid_reranked")
        self.assertGreater(stage_counts["dense"],0)
        self.assertGreater(stage_counts["sparse"],0)
        self.assertGreater(stage_counts["rrf"],0)
        self.assertEqual(stage_counts["retrieved"],len(exact))
        self.assertEqual(exact[0]["metadata"]["retrieval_counts"],stage_counts)
        baseline=search("thread","distinctive alpha policy code",user_id="owner",basic=True)
        self.assertTrue(baseline)
        self.assertEqual(baseline[0]["metadata"]["retrieval_pipeline"],"dense")
        self.assertEqual(baseline[0]["metadata"]["embedding_model"],document_index.DENSE)
        selected=search("thread","ULTRA-UNIQUE-731",user_id="owner",document_ids=["doc2"],rerank=False)
        self.assertTrue(selected)
        self.assertEqual({item["metadata"]["document_id"] for item in selected},{"doc2"})
        compared=search("thread","ULTRA-UNIQUE-731",user_id="owner",document_ids=["doc1","doc2"],rerank=False)
        self.assertEqual({item["metadata"]["document_id"] for item in compared},{"doc1","doc2"})

    def test_selected_document_scope_filters_server_authorized_retrieval_scope(self):
        state = {"messages": [HumanMessage(content="Compare the uploaded documents.")]}
        config = {"configurable": {"thread_id": "thread", "user_id": "owner", "document_ids": ["doc2"]}}
        with patch("langgraph_rag_backend._invoke_structured", return_value=IntentDecision(route="documents")):
            result = classify_intent(state, config)
        self.assertEqual(result["authorized_document_scope"], ["doc2"])

    def test_selected_document_question_does_not_take_speculative_web_route(self):
        state = {"messages": [HumanMessage(content="What is the latest web update about Northstar Systems?")]}
        config = {"configurable": {"thread_id": "thread", "user_id": "owner", "document_ids": ["doc2"]}}
        with patch("langgraph_rag_backend._invoke_structured", return_value=IntentDecision(route="web")):
            result = classify_intent(state, config)
        self.assertEqual(result["selected_route"], "documents")
        self.assertEqual(result["authorized_document_scope"], ["doc2"])

    def test_rrf_deduplicates_a_chunk_returned_by_both_branches(self):
        candidate={"doc":"doc1","page":2,"body":"same","chunk_id":"c","qdrant_score":0.8}
        result=reciprocal_rank_fusion([candidate],[candidate],k=60)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]["dense_rank"],1)
        self.assertEqual(result[0]["sparse_rank"],1)
        self.assertAlmostEqual(result[0]["rrf_score"],2/61)

    def test_hashed_sparse_vectors_have_unique_sorted_indices(self):
        vector=document_index.HashedBM25Sparse._vector("Zebra apple zebra banana")
        self.assertEqual(vector.indices,sorted(set(vector.indices)))
        self.assertEqual(len(vector.indices),len(vector.values))
        same_terms=document_index.HashedBM25Sparse._vector("BANANA zebra apple zebra")
        self.assertEqual(vector.indices,same_terms.indices)

    def test_empty_retrieval_and_cross_user_access(self):
        with db() as conn:
            conn.execute("DELETE FROM docs")
        self.assertEqual(search("thread","question",user_id="owner"),[])
        from fastapi import HTTPException
        with self.assertRaises(HTTPException):
            search("thread","ULTRA-UNIQUE-731",user_id="visitor")

    def test_ready_document_text_is_used_when_hybrid_vectors_return_no_matches(self):
        with db() as conn:
            conn.execute("UPDATE docs SET embedding_model='BAAI/bge-base-en-v1.5' WHERE id='doc1'")
            conn.execute("INSERT INTO passages(body,doc,thread,page) VALUES (?,'doc1','thread',2)",
                         ("The platform coordinates campaigns through several connected services.",))
        self.qdrant.delete(document_index.COLLECTION,models.Filter(must=[
            models.FieldCondition(key="document_id",match=models.MatchAny(any=["doc1","doc2"]))
        ]))
        counts={}
        result=search("thread","how this reachinbox architecture work",user_id="owner",document_ids=["doc1"],
                      return_candidates=True,rerank=False,diagnostics=counts.update)
        self.assertEqual(len(result),1)
        self.assertIn("connected services",result[0]["content"])
        self.assertEqual(result[0]["metadata"]["retrieval_pipeline"],"hybrid_text_fallback")
        self.assertEqual(counts["text_fallback"],1)
        self.assertEqual(counts["retrieved"],1)

    def test_model_mismatch_uses_authorized_lexical_fallback_during_reindex(self):
        with db() as conn:
            conn.execute("UPDATE docs SET embedding_model='BAAI/bge-base-en-v1.5'")
            conn.execute("INSERT INTO passages(body,doc,thread,page) VALUES (?,'doc1','thread',2)",
                         ("The policy code is ULTRA-UNIQUE-731.",))
        result=search("thread","ULTRA-UNIQUE-731",user_id="owner",rerank=False)
        self.assertTrue(result)
        self.assertIn("doc1",{item["metadata"]["document_id"] for item in result})
        self.assertEqual(result[0]["metadata"]["retrieval_pipeline"],"hybrid_rrf")

    def test_reranker_failure_falls_back_to_fused_ranking(self):
        with patch("document_index.ranker",side_effect=RuntimeError("unavailable")):
            result=search("thread","ULTRA-UNIQUE-731",user_id="owner")
        self.assertTrue(result)
        self.assertEqual(result[0]["metadata"]["retrieval_pipeline"],"hybrid_rrf")
        self.assertIsNone(result[0]["metadata"]["reranker_score"])

    def test_version_one_documents_remain_searchable_until_reindexed(self):
        self.qdrant.create_collection(document_index.LEGACY_COLLECTION,
            vectors_config=models.VectorParams(size=384,distance=models.Distance.COSINE))
        body="Legacy source contains ULTRA-UNIQUE-731 evidence."
        self.qdrant.upsert(document_index.LEGACY_COLLECTION,[models.PointStruct(id=11,
            vector=[1.0]+[0.0]*383,payload={"user_id":"owner","thread_id":"thread",
            "document_id":"doc2","chunk_id":"old-chunk","page":1,"body":body,
            "filename":"semantic.pdf"})])
        self.qdrant.delete(document_index.COLLECTION,models.Filter(must=[
            models.FieldCondition(key="document_id",match=models.MatchValue(value="doc2"))]))
        with db() as conn:
            conn.execute("UPDATE docs SET vector_version=1 WHERE id='doc2'")
            conn.execute("INSERT INTO passages(body,doc,thread,page) VALUES (?,'doc2','thread',1)",(body,))
        result=search("thread","ULTRA-UNIQUE-731",user_id="owner",rerank=False)
        self.assertIn("doc2",{item["metadata"]["document_id"] for item in result})
        self.assertEqual(next(item for item in result if item["metadata"]["document_id"]=="doc2")
                         ["metadata"]["chunk_id"],"old-chunk")
        with db() as conn:
            conn.execute("UPDATE docs SET vector_version=2 WHERE id='doc2'")
            conn.execute("UPDATE docs SET embedding_model=? WHERE id='doc2'",(document_index.DENSE,))
        result=search("thread","ULTRA-UNIQUE-731",user_id="owner",rerank=False)
        self.assertNotIn("doc2",{item["metadata"]["document_id"] for item in result})

    def test_original_thread_filename_legacy_payload_is_mapped_safely(self):
        self.qdrant.create_collection(document_index.LEGACY_COLLECTION,
            vectors_config=models.VectorParams(size=384,distance=models.Distance.COSINE))
        with db() as conn:
            conn.execute("UPDATE docs SET vector_version=1,embedding_model='' WHERE id='doc1'")
        self.qdrant.upsert(document_index.LEGACY_COLLECTION,[models.PointStruct(id=21,
            vector=[1.0]+[0.0]*383,payload={"thread_id":"thread","filename":"exact.pdf",
            "page":3,"page_content":"Legacy page evidence for ULTRA-UNIQUE-731."})])
        result=search("thread","ULTRA-UNIQUE-731",user_id="owner",rerank=False)
        legacy=next(item for item in result if item["metadata"]["document_id"]=="doc1")
        self.assertEqual(legacy["metadata"]["source_filename"],"exact.pdf")
        self.assertEqual(legacy["metadata"]["page_number"],3)
        self.assertEqual(legacy["metadata"]["chunk_id"],"21")
        self.assertIn("Legacy page evidence",legacy["content"])

    def test_indexing_writes_versioned_named_vectors_and_provenance(self):
        doc_id=str(uuid4())
        with db() as conn:
            conn.execute("INSERT INTO docs(id,thread,filename,status,original,created) VALUES (?,'thread',?,'queued',?,0)",
                         (doc_id,"upload.txt",b"The new indexed sparse phrase."))
        vector=SimpleNamespace(tolist=lambda:[1.0]+[0.0]*383)
        sparse=SimpleNamespace(indices=[22],values=[0.7])
        with patch("document_index.dense_model",return_value=SimpleNamespace(
                passage_embed=lambda _texts, **_kwargs:iter([vector]))), patch("document_index.sparse_model",return_value=
                SimpleNamespace(embed=lambda _texts, **_kwargs:iter([sparse]))):
            document_index.index_document(doc_id)
        points,_=self.qdrant.scroll(document_index.COLLECTION,with_payload=True,with_vectors=True)
        point=next(point for point in points if point.payload.get("document_id")==doc_id)
        self.assertEqual(set(point.vector),{"dense","sparse"})
        self.assertEqual(point.payload["vector_version"],2)
        self.assertEqual(point.payload["embedding_model"],document_index.DENSE)
        self.assertEqual(point.payload["source_filename"],"upload.txt")
        self.assertTrue(point.payload["chunk_id"])
        self.assertEqual(point.payload["page_number"],1)

    def test_pdf_outline_sections_and_original_page_numbers_reach_qdrant(self):
        import pymupdf

        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((60,60),"Revenue was 100 million in the first year.")
            pdf.new_page().insert_text((60,60),"Revenue was 120 million in the second year.")
            pdf.set_toc([[1,"Annual results",1],[2,"Revenue growth",2]])
            body=pdf.tobytes()
        sections=document_index.pdf_page_sections(body,"annual-report.pdf")
        self.assertEqual(sections,{1:"Annual results",2:"Annual results > Revenue growth"})

        doc_id=str(uuid4())
        with db() as conn:
            conn.execute("INSERT INTO docs(id,thread,filename,status,original,created) "
                         "VALUES (?,'thread','annual-report.pdf','queued',?,0)",(doc_id,body))
        vector=SimpleNamespace(tolist=lambda:[1.0]+[0.0]*383)
        sparse_provider=document_index.HashedBM25Sparse()
        with patch("document_index.dense_model",return_value=SimpleNamespace(
                passage_embed=lambda texts,**_kwargs:iter([vector for _ in texts]),
                query_embed=lambda _text,**_kwargs:iter([vector]))), patch(
                "document_index.sparse_model",return_value=sparse_provider):
            document_index.index_document(doc_id)
        points,_=self.qdrant.scroll(document_index.COLLECTION,with_payload=True,with_vectors=True)
        indexed=[point.payload for point in points if point.payload.get("document_id")==doc_id]
        self.assertEqual({item["page_number"] for item in indexed},{1,2})
        self.assertEqual({item["section"] for item in indexed},set(sections.values()))
        self.assertEqual(len({item["chunk_id"] for item in indexed}),len(indexed))
        stage_counts={}
        with patch("document_index.dense_model",return_value=SimpleNamespace(
                query_embed=lambda _text,**_kwargs:iter([vector]))), patch(
                "document_index.sparse_model",return_value=sparse_provider):
            retrieved=document_index.search("thread","Revenue was 120 million in the second year.",
                user_id="owner",document_ids=[doc_id],return_candidates=True,rerank=False,
                diagnostics=stage_counts.update)
        self.assertTrue(retrieved)
        page_two=next(item for item in retrieved if item["metadata"]["page_number"]==2)
        self.assertIn("Revenue was 120 million in the second year.",page_two["content"])
        self.assertEqual(page_two["metadata"]["document_id"],doc_id)
        self.assertGreater(stage_counts["dense"],0)
        self.assertGreater(stage_counts["sparse"],0)
        self.assertGreater(stage_counts["rrf"],0)
        self.assertEqual(stage_counts["retrieved"],len(retrieved))

    def test_low_memory_indexing_embeds_and_persists_one_chunk_at_a_time(self):
        doc_id=str(uuid4())
        with db() as conn:
            conn.execute("INSERT INTO docs(id,thread,filename,status,original,created) VALUES (?,'thread',?,'queued',?,0)",
                         (doc_id,"upload.txt",("chunk text "*300).encode()))
        vector=SimpleNamespace(tolist=lambda:[1.0]+[0.0]*383)
        sparse=SimpleNamespace(indices=[22],values=[0.7])
        embed=Mock(side_effect=lambda _texts,**_kwargs:iter([vector]))
        sparse_embed=Mock(side_effect=lambda texts:iter([sparse for _ in texts]))
        with patch.dict(os.environ,{"EMBEDDING_LOW_MEMORY":"true"}), patch(
            "document_index.dense_model",return_value=SimpleNamespace(passage_embed=embed)
        ), patch("document_index.sparse_model",return_value=SimpleNamespace(embed=sparse_embed)):
            document_index.index_document(doc_id)
        self.assertGreater(embed.call_count,1)
        self.assertTrue(all(call.kwargs.get("batch_size")==1 for call in embed.call_args_list))
        with db() as conn:
            record=conn.execute("SELECT status,chunks FROM docs WHERE id=?",(doc_id,)).fetchone()
            passages=conn.execute("SELECT COUNT(*) AS count FROM passages WHERE doc=?",(doc_id,)).fetchone()["count"]
        self.assertEqual(record["status"],"ready")
        self.assertEqual(record["chunks"],passages)

    def test_startup_marks_abandoned_in_process_indexes_retryable(self):
        with db() as conn:
            conn.execute("INSERT INTO docs(id,thread,filename,status,original,created) VALUES ('stale-a','thread','a.txt','indexing',?,0)",(b"a",))
            conn.execute("INSERT INTO docs(id,thread,filename,status,original,created) VALUES ('stale-b','thread','b.txt','queued',?,0)",(b"b",))
        with patch.dict(os.environ,{"REDIS_URL":""}):
            self.assertEqual(document_index.recover_interrupted_indexes(),2)
        statuses={row["id"]:row["status"] for row in rows(
            "SELECT id,status FROM docs WHERE id IN ('stale-a','stale-b')")}
        self.assertEqual(statuses,{"stale-a":"failed","stale-b":"failed"})
        with patch.dict(os.environ,{"REDIS_URL":"redis://worker.example"}):
            self.assertEqual(document_index.recover_interrupted_indexes(),0)

    def test_followup_query_uses_structured_rewrite_and_standalone_question_skips_it(self):
        state={"messages":[HumanMessage(content="Compare Acme and Beta revenue."),
                           AIMessage(content="Acme grew faster."),
                           HumanMessage(content="What about its major risks?")],
               "original_query":"What about its major risks?","rewritten_query":"What about its major risks?",
               "retrieval_retry_count":0}
        self.assertTrue(__import__("langgraph_rag_backend").needs_context_rewrite(state["original_query"],
            [{"role":"user","text":"Compare Acme and Beta revenue."}]))
        needs_context=__import__("langgraph_rag_backend").needs_context_rewrite
        self.assertTrue(needs_context("Revenue growth?",[{"role":"user","text":"Compare Acme and Beta."}]))
        self.assertFalse(needs_context("What risks does Acme report?",[{"role":"user","text":"Hi."}]))
        self.assertFalse(needs_context("Compare Acme and Beta revenues.",[{"role":"user","text":"Hi."}]))

        class Structured:
            def with_structured_output(_self,schema, **kwargs):
                self.assertIs(schema,QueryRewrite)
                self.assertEqual(kwargs["method"], "json_schema")
                return SimpleNamespace(invoke=lambda *_a,**_k:{"needs_rewrite":True,
                    "standalone_query":"Compare major business risks of Acme and Beta"})

        config={"configurable":{"model":"openai/gpt-oss-120b"}}
        with patch("langgraph_rag_backend.client",return_value=Structured()):
            rewritten=rewrite_query(state,config)
        self.assertEqual(rewritten["rewritten_query"],"Compare major business risks of Acme and Beta")
        simple={"messages":[HumanMessage(content="What risks does Acme report?")],
                "original_query":"What risks does Acme report?","rewritten_query":"What risks does Acme report?",
                "retrieval_retry_count":0}
        with patch("langgraph_rag_backend.client",side_effect=AssertionError("should not rewrite")):
            skipped=rewrite_query(simple,config)
        self.assertEqual(skipped["rewritten_query"],simple["original_query"])


if __name__=="__main__":
    unittest.main()
