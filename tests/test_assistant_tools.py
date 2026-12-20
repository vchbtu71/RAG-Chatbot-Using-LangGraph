import os
import unittest
from unittest.mock import patch

import requests

from assistant_tools import calculator, get_stock_price, web_search


class AssistantToolTests(unittest.TestCase):
    def test_calculator_success_and_safe_failures(self):
        self.assertEqual(calculator.invoke({"first_num": 8, "second_num": 2, "operation": "div"})["result"], 4)
        self.assertEqual(calculator.invoke({"first_num": 8, "second_num": 2, "operation": "mul"})["result"], 16)
        self.assertIn("error", calculator.invoke({"first_num": 8, "second_num": 0, "operation": "div"}))
        self.assertIn("error", calculator.invoke({"first_num": 1, "second_num": 2, "operation": "bad"}))

    def test_web_search_missing_key_success_and_invalid_response(self):
        with patch.dict(os.environ, {"TAVILY_API_KEY": ""}):
            self.assertEqual(web_search.invoke({"query": "current policy"}), {"error": "unavailable"})
        response = type("Response", (), {"raise_for_status": lambda self: None,
            "json": lambda self: {"results": [{"title": str(i)} for i in range(7)]}})()
        with patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"}), patch(
            "assistant_tools.requests.post", return_value=response
        ) as post:
            result = web_search.invoke({"query": "current policy"})
        self.assertEqual(len(result["results"]), 5)
        self.assertEqual(post.call_args.kwargs["timeout"], 20)
        invalid = type("Response", (), {"raise_for_status": lambda self: None, "json": lambda self: []})()
        with patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"}), patch(
            "assistant_tools.requests.post", return_value=invalid
        ):
            self.assertEqual(web_search.invoke({"query": "current policy"}), {"error": "invalid_response"})

    def test_web_search_and_stock_provider_failures_are_sanitized(self):
        with patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"}), patch(
            "assistant_tools.requests.post", side_effect=requests.Timeout("private")
        ):
            self.assertEqual(web_search.invoke({"query": "current policy"}), {"error": "unavailable"})
        with patch.dict(os.environ, {"ALPHA_VANTAGE_API_KEY": ""}):
            self.assertIn("error", get_stock_price.invoke({"symbol": "ACME"}))
        quote = type("Response", (), {"raise_for_status": lambda self: None,
            "json": lambda self: {"Global Quote": {"price": "42"}}})()
        with patch.dict(os.environ, {"ALPHA_VANTAGE_API_KEY": "test-key"}), patch(
            "assistant_tools.requests.get", return_value=quote
        ):
            self.assertEqual(get_stock_price.invoke({"symbol": "ACME"})["Global Quote"]["price"], "42")
        with patch.dict(os.environ, {"ALPHA_VANTAGE_API_KEY": "test-key"}), patch(
            "assistant_tools.requests.get", side_effect=requests.Timeout("private")
        ):
            self.assertEqual(get_stock_price.invoke({"symbol": "ACME"}), {"error": "The tool request failed."})


if __name__ == "__main__":
    unittest.main()
