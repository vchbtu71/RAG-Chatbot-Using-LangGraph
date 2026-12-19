import json
import os
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from observability import ExecutionTrace, export, safe_metadata, _QUEUE

class ObservabilityTests(unittest.TestCase):
    def test_successful_trace_is_content_free_and_correlated(self):
        calls=[]
        with patch('observability.export', side_effect=lambda method, **payload: calls.append((method,payload))):
            trace=ExecutionTrace('request-123','private-conversation')
            trace.node({'node':'generate_answer','status':'started'})
            trace.on_chat_model_start({}, ['SECRET prompt'], run_id='llm-id')
            trace.on_llm_end(SimpleNamespace(llm_output={'token_usage':{'prompt_tokens':12,'completion_tokens':3}}, generations=['PRIVATE answer']),run_id='llm-id')
            trace.node({'node':'generate_answer','status':'completed','duration_ms':5})
            trace.finish({'selected_route':'documents','termination_status':'completed','evidence':[{'content':'PRIVATE document'}]}, input_tokens=12)
        serialized=json.dumps(calls,default=str)
        for private in ['SECRET prompt','PRIVATE answer','PRIVATE document','private-conversation']:
            self.assertNotIn(private,serialized)
        self.assertEqual(calls[1][1]['parent_run_id'],trace.run_id)
        self.assertEqual(calls[2][1]['parent_run_id'],calls[1][1]['id'])
        self.assertIn('input_tokens',serialized)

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

if __name__=='__main__': unittest.main()
