"""Tests are offline: never send traces to LangSmith (set before src.llm loads .env)."""

import os

os.environ["LANGSMITH_TRACING"] = "false"
