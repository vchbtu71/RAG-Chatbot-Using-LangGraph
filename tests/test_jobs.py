import importlib
import os
import unittest
from unittest.mock import patch


class CeleryConfigurationTests(unittest.TestCase):
    def test_index_task_uses_late_ack_and_calls_existing_indexer(self):
        import document_index
        called = []

        def fake_index_document(document_id):
            called.append(document_id)

        with patch.dict(os.environ, {"REDIS_URL": "redis://test.invalid:6379/0"}), patch.object(
            document_index, "index_document", fake_index_document
        ):
            import jobs

            importlib.reload(jobs)
            jobs.run_index.run("owned-doc")
            self.assertEqual(jobs.worker.conf.task_acks_late, True)
            self.assertEqual(jobs.worker.conf.task_reject_on_worker_lost, True)
            self.assertEqual(jobs.worker.conf.worker_prefetch_multiplier, 1)
            self.assertEqual(called, ["owned-doc"])


if __name__ == "__main__":
    unittest.main()
