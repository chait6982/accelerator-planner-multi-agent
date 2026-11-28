"""Shared pytest fixtures. Forces the offline MockLLM so tests are free and deterministic."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(autouse=True)
def offline_llm(monkeypatch):
    """Never hit a real API in tests, even if a key is set locally."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture
def run_dir(tmp_path):
    """Write run.log / trace.json into a temp folder, not the repo."""
    return str(tmp_path / "runs")
