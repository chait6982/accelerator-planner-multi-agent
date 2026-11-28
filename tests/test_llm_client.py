"""Unit tests: LLM factory (strategy pattern) and deterministic MockLLM routing."""
import pytest

from core import llm_client
from core.llm_client import LLMResponse, MockLLM, get_llm


def test_factory_returns_mock_without_api_key():
    assert isinstance(get_llm(), MockLLM)


def test_factory_returns_real_client_when_key_set(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    sentinel = object()
    monkeypatch.setattr(llm_client, "AnthropicLLM", lambda: sentinel)
    assert get_llm() is sentinel


def test_mock_is_deterministic():
    llm = MockLLM()
    prompt = "Research the market for the fintech domain."
    assert llm.complete(prompt).text == llm.complete(prompt).text


def test_mock_response_shape():
    resp = MockLLM().complete("anything")
    assert isinstance(resp, LLMResponse)
    assert resp.provider == "mock"
    assert resp.model == "mock-deterministic-v1"


@pytest.mark.parametrize(
    "prompt, expected",
    [
        ("Research the market for the healthtech domain", "Market research — healthtech"),
        ("Recommend funding and grants for climatetech", "Funding recommendations — climatetech"),
        ("Draft a pitch deck outline for fintech", "Draft pitch deck outline — fintech"),
        ("Critique the pitch outline for fintech", "Critique of the draft outline"),
        ("Refine the pitch outline for fintech", "Refined pitch outline"),
    ],
)
def test_mock_routes_by_role(prompt, expected):
    assert expected in MockLLM().complete(prompt).text


def test_mock_routes_on_instruction_not_recalled_context():
    """Keywords inside recalled memory must not hijack the step (regression guard)."""
    prompt = "Refine the pitch outline for fintech.\n\nPrior context:\nmarket research trends"
    assert "Refined pitch outline" in MockLLM().complete(prompt).text


def test_unknown_domain_falls_back_to_general():
    assert "Market research — general" in MockLLM().complete("Research the market for agritech").text
