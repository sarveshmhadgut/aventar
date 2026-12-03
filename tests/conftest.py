"""
conftest.py: Shared pytest configuration and mock credential fallbacks for offline test execution.
"""

import os

os.environ.setdefault("GOOGLE_API_KEY", "mock-google-api-key")
os.environ.setdefault("LANGCHAIN_API_KEY", "mock-langchain-api-key")
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
os.environ.setdefault("LANGSMITH_TRACING", "false")
