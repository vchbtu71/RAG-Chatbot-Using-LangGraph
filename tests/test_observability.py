import json
import logging
import os
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from observability import ExecutionTrace, export, export_error_details, safe_metadata, _silence_sdk_logging, _QUEUE

class ObservabilityTests(unittest.TestCase):
    def test_successful_trace_is_content_free_and_correlated(self):
        calls=[]
        with patch('observability.export', side_effect=lambda method, **payload: calls.append((method,payload))):
            trace=ExecutionTrace('request-123','private-conversation')
            trace.node({'node':'generate_answer','status':'started'})
            trace.on_chat_model_start({}, ['SECRET prompt'], run_id='llm-id')
            trace.on_llm_end(SimpleNamespace(llm_output={'token_usage':{'prompt_tokens':12,'completion_tokens':3}}, generations=['PRIVATE answer']),run_id='llm-id')
            trace.node({'node':'generate_answer','status':'completed','duration_ms':5})
            trace.finish({'selected_route':'documents','termination_status':'completed','evidence':[{'content':'PRIVATE document'}],
                          'authorized_document_scope':['PRIVATE DOCUMENT ID'], 'ready_document_count':1,
                          'requested_document_count':1, 'document_scope_explicit':True,
                          'retrieval_counts':{'dense':0,'sparse':0,'rrf':0,'candidates':0,'text_fallback':2,
                                              'passage_rows':30,'reranked':2,'context_candidates':2,'context_accepted':0,
                                              'private':'SECRET'}}, input_tokens=12)
        serialized=json.dumps(calls,default=str)
        for private in ['SECRET prompt','PRIVATE answer','PRIVATE document','private-conversation']:
            self.assertNotIn(private,serialized)
        self.assertEqual(calls[1][1]['parent_run_id'],trace.run_id)
        self.assertEqual(calls[2][1]['parent_run_id'],calls[1][1]['id'])
        self.assertIn('input_tokens',serialized)
        execution=calls[-1][1]['outputs']
        self.assertEqual(execution['retrieval_fallback'],2)
        self.assertEqual(execution['retrieval_context_candidates'],2)
        self.assertEqual(execution['retrieval_context_accepted'],0)
        self.assertEqual(execution['retrieval_passage_rows'],30)
        self.assertEqual(execution['authorized_document_count'],1)
        self.assertTrue(execution['document_scope_explicit'])
        self.assertNotIn('private',execution)
        self.assertNotIn('PRIVATE DOCUMENT ID',serialized)

    def test_tool_failure_and_retries_are_recorded_without_error_text(self):
        calls=[]
        with patch('observability.export', side_effect=lambda method, **payload: calls.append(payload)):
            trace=ExecutionTrace('r','t')
            for retry in range(2):
                trace.node({'node':'execute_web_search','status':'started'})
                trace.node({'node':'execute_web_search','status':'completed','failed':True,'error_type':'SECRET'})
            trace.finish({'termination_status':'tool_failed','error_status':'private error','generation_retry_count':2})
        self.assertEqual(sum(c.get('error')=='execution_failed' for c in calls),3)
        self.assertNotIn('SECRET',json.dumps(calls,default=str))
        self.assertEqual(calls[-1]['outputs']['generation_retry_count'],2)

    def test_disabled_tracing_does_not_enqueue(self):
        before=_QUEUE.qsize()
        with patch.dict(os.environ,{'LANGSMITH_TRACING':'false','LANGSMITH_API_KEY':'secret'}):
            export('create_run',inputs={'secret':'password'})
        self.assertEqual(_QUEUE.qsize(),before)

    def test_export_failures_do_not_escape(self):
        with patch.dict(os.environ,{'LANGSMITH_TRACING':'true','LANGSMITH_API_KEY':'secret'}), patch('observability.threading.Thread',side_effect=RuntimeError('secret')):
            export('create_run',inputs={})

    def test_metadata_uses_allowlist(self):
        self.assertEqual(safe_metadata({'authorization':'bearer secret','content':'private','input_tokens':10}),{'input_tokens':10})

    def test_ingestion_stage_timings_are_visible_without_document_content(self):
        metadata = safe_metadata({
            'parse_ms': 12, 'chunk_ms': 3, 'dense_prepare_ms': 44,
            'sparse_embed_ms': 2, 'qdrant_upsert_ms': 90,
            'chunk_count': 16, 'embedding_batches': 1,
            'embedding_provider': 'qdrant_cloud', 'content': 'private text',
        })
        self.assertEqual(metadata, {
            'parse_ms': 12, 'chunk_ms': 3, 'dense_prepare_ms': 44,
            'sparse_embed_ms': 2, 'qdrant_upsert_ms': 90,
            'chunk_count': 16, 'embedding_batches': 1,
            'embedding_provider': 'qdrant_cloud',
        })

    def test_export_error_diagnostics_hide_error_contents(self):
        private = RuntimeError('Bearer secret and private document')
        http_error = RuntimeError('private response body')
        http_error.response = SimpleNamespace(status_code=403, text='private response body')
        private.__cause__ = http_error
        details = export_error_details(private)
        self.assertEqual(details, {'error_type':'RuntimeError','cause_type':'RuntimeError','http_status':403})
        self.assertNotIn('secret', json.dumps(details))
        self.assertNotIn('private', json.dumps(details))

    def test_sdk_tracebacks_are_suppressed(self):
        sdk_logger = logging.getLogger('langsmith.client')
        original = sdk_logger.disabled
        try:
            sdk_logger.disabled = False
            _silence_sdk_logging()
            self.assertTrue(sdk_logger.disabled)
        finally:
            sdk_logger.disabled = original

if __name__=='__main__': unittest.main()
