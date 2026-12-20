"""Keep ordinary tests from exporting traces to hosted LangSmith."""

import os

# The explicit observability tests can opt in with patch.dict during their test.
# Force both supported LangSmith switches off before importing application modules.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
