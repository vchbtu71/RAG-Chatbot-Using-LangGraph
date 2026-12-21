import unittest

from api import calculate_answer_usage


class ResponseAnalyticsUsageTests(unittest.TestCase):
    def test_aggregates_tokens_and_model_specific_costs_across_llm_calls(self):
        result = calculate_answer_usage({
            "model-a": {"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
            "model-b": {"input_tokens": 80, "output_tokens": 20, "total_tokens": 100},
        }, "model-a", {"model-a": (2.0, 4.0), "model-b": (1.0, 2.0)})
        self.assertEqual(result, {"input_tokens": 200, "output_tokens": 50,
            "token_usage_status": "complete", "cost_usd": 0.00048})

    def test_incomplete_provider_usage_is_partial_and_not_priced(self):
        result = calculate_answer_usage({
            "model-a": {"input_tokens": 12},
            "model-b": {"output_tokens": 3},
        }, "model-a", {"model-a": (1.0, 1.0)})
        self.assertEqual(result, {"input_tokens": 12, "output_tokens": 3,
            "token_usage_status": "partial", "cost_usd": None})

    def test_missing_provider_usage_and_pricing_are_unavailable(self):
        missing = calculate_answer_usage({}, "model-a", {"model-a": (1.0, 1.0)})
        unpriced = calculate_answer_usage({
            "model-a": {"input_tokens": 12, "output_tokens": 3},
        }, "model-a", {})
        self.assertEqual(missing, {"input_tokens": None, "output_tokens": None,
            "token_usage_status": "unavailable", "cost_usd": None})
        self.assertIsNone(unpriced["cost_usd"])


if __name__ == "__main__":
    unittest.main()
