import os
import threading
import time
import unittest
from unittest.mock import patch, Mock

from fastapi.testclient import TestClient
import api


class ReadinessTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api.app)
        api._readiness_state = "ready"
        with api._readiness_lock:
            pending = api._readiness_future
        if pending is not None and not pending.done():
            pending.result(timeout=5)
        with api._readiness_lock:
            if api._readiness_future is pending:
                api._readiness_future = None
        self.env = patch.dict(os.environ, {"QDRANT_URL":"https://qdrant.invalid"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.addCleanup(setattr, api, "_readiness_state", "ready")

    def test_health_compatibility(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status":"ok"})

    def test_success_and_no_model_initialization(self):
        with patch.object(api, "_dependency_checks", return_value={"database":"ready","qdrant":"ready"}) as probe, \
             patch("document_index.vectors") as vectors, \
             patch("document_index.dense_model", side_effect=AssertionError("model load")):
            response = self.client.get("/api/ready")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status":"ready","checks":{"database":"ready","qdrant":"ready"}})
        probe.assert_called_once()

    def test_readiness_uses_dedicated_qdrant_timeout_client(self):
        api._readiness_qdrant_client.cache_clear()
        normal = Mock(name="normal_retrieval_qdrant_client")
        readiness = Mock(name="dedicated_readiness_qdrant_client")
        with patch("document_index.vectors", return_value=normal), \
             patch("qdrant_client.QdrantClient", return_value=readiness) as constructor:
            os.environ["READINESS_QDRANT_TIMEOUT_SECONDS"] = "0.75"
            client = api._readiness_qdrant_client()
            self.assertIs(client, api._readiness_qdrant_client())
            normal_client = __import__("document_index").vectors()
            self.assertIsNot(client, normal_client)
            constructor.assert_called_once_with(
                url="https://qdrant.invalid", api_key=os.environ.get("QDRANT_API_KEY", "").strip() or None,
                timeout=0.75, check_compatibility=False)
            # The normal retrieval client is never mutated or reconstructed by readiness setup.
            self.assertEqual(normal.mock_calls, [])
            constructor.assert_called_once()
        os.environ.pop("READINESS_QDRANT_TIMEOUT_SECONDS", None)
        api._readiness_qdrant_client.cache_clear()

    def test_initializing(self):
        api._readiness_state = "initializing"
        with patch.object(api, "db", side_effect=AssertionError("must not probe")):
            response = self.client.get("/api/ready")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"status":"initializing","checks":{}})

    def test_database_failure_and_optional_qdrant(self):
        with patch.object(api, "_dependency_checks", return_value={"database":"unavailable","qdrant":"optional"}):
            response = self.client.get("/api/ready")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"status":"unavailable","checks":{"database":"unavailable","qdrant":"optional"}})
        self.assertNotIn("secret", response.text)

    def test_qdrant_failure_and_recovery(self):
        with patch.object(api, "_dependency_checks", side_effect=[{"database":"ready","qdrant":"unavailable"},{"database":"ready","qdrant":"ready"}]):
            failed = self.client.get("/api/ready")
            pending = api._readiness_future
            if pending is not None: pending.result(timeout=1)
            for _ in range(100):
                with api._readiness_lock:
                    if api._readiness_future is None: break
                time.sleep(.005)
            recovered = self.client.get("/api/ready")
        self.assertEqual(failed.status_code, 503)
        self.assertEqual(recovered.status_code, 200)
        self.assertNotIn("private endpoint", failed.text)

    def test_probe_timeout(self):
        with patch.object(api, "_dependency_checks", side_effect=lambda: time.sleep(3)):
            response = self.client.get("/api/ready")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"status":"unavailable","checks":{"probe":"timeout"}})

    def test_concurrent_requests_share_probe(self):
        entered, release = threading.Event(), threading.Event()
        def slow():
            entered.set(); release.wait(4)
            return {"database":"ready","qdrant":"optional"}
        with patch.object(api, "_dependency_checks", side_effect=slow) as probe:
            first = None
            try:
                first = api._start_or_reuse_readiness_probe()
                self.assertTrue(entered.wait(.5))
                second = api._start_or_reuse_readiness_probe()
                self.assertIs(first, second)
                self.assertEqual(probe.call_count, 1)
            finally:
                release.set()
                if first is not None: first.result(timeout=5)
            for _ in range(100):
                if api._readiness_future is None: break
                time.sleep(.005)
            self.assertIsNone(api._readiness_future)

    def test_repeated_timeouts_reuse_slow_worker(self):
        entered, release = threading.Event(), threading.Event()
        calls = []
        def slow():
            calls.append(1); entered.set(); release.wait(4)
            return {"database":"ready","qdrant":"optional"}
        with patch.object(api, "_dependency_checks", side_effect=slow):
            shared = None
            try:
                shared = api._start_or_reuse_readiness_probe()
                self.assertTrue(entered.wait(.5))
                for _ in range(8): self.assertIs(shared, api._start_or_reuse_readiness_probe())
                self.assertEqual(len(calls), 1)
            finally:
                release.set()
                if shared is not None: shared.result(timeout=5)
        for _ in range(100):
            if api._readiness_future is None: break
            time.sleep(.005)
        self.assertIsNone(api._readiness_future)


if __name__ == "__main__": unittest.main()
