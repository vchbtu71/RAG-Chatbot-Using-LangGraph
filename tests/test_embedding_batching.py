import os
import unittest
from unittest.mock import patch

import document_index as di


class MockDense:
    def __init__(self): self.calls = []
    def passage_embed(self, texts, batch_size):
        self.calls.append((len(texts), batch_size))
        return [[float(i)] for i, _ in enumerate(texts)]


class EmbeddingBatchTests(unittest.TestCase):
    def test_supported_batch_sizes_reach_provider(self):
        for size in (1, 2, 4, 8, 16):
            dense = MockDense()
            with self.subTest(size=size), patch.dict(os.environ, {"EMBEDDING_LOW_MEMORY":"false", "EMBEDDING_BATCH_SIZE":str(size)}), \
                 patch("document_index.EMBEDDING_PROVIDER", "local"), patch("document_index.dense_model", return_value=dense):
                result = di.embed_passages(["a", "b", "c"])
                self.assertEqual(len(result), 3)
                self.assertEqual(dense.calls, [(3, size)])

    def test_low_memory_default_is_one(self):
        with patch.dict(os.environ, {"EMBEDDING_LOW_MEMORY":"true"}, clear=False):
            os.environ.pop("EMBEDDING_BATCH_SIZE", None)
            self.assertEqual(di.embedding_batch_size(), 1)

    def test_cloud_inference_batches_when_worker_is_low_memory(self):
        with patch.dict(os.environ, {"EMBEDDING_LOW_MEMORY":"true"}, clear=False), \
             patch("document_index.EMBEDDING_PROVIDER", "qdrant_cloud"):
            os.environ.pop("EMBEDDING_BATCH_SIZE", None)
            self.assertEqual(di.embedding_batch_size(), 16)

    def test_invalid_batch_is_rejected(self):
        with patch.dict(os.environ, {"EMBEDDING_BATCH_SIZE":"3"}):
            with self.assertRaises(ValueError): di.embedding_batch_size()


if __name__ == "__main__": unittest.main()
