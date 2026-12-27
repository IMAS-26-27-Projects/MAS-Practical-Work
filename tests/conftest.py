"""Shared fixtures."""

import pytest


@pytest.fixture(autouse=True)
def no_llm_unless_marked(request, monkeypatch):
    """Ignore ATC_USE_LLM from a local .env, except in tests marked llm."""
    if request.node.get_closest_marker("llm") is None:
        monkeypatch.delenv("ATC_USE_LLM", raising=False)
