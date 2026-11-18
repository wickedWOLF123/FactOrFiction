"""Offline tests for tools.allowed_search_tools: a disallowed search tool is rerouted."""

import json
from datetime import date

import pytest

from src.config import load_budgets
from src.schemas import SearchResult
from src.tools import guard
from src.tracing import Tracer


def scored_budgets():
    """What the eval runner uses for scored runs: web_search only."""
    b = load_budgets()
    return b.model_copy(update={"tools": b.tools.model_copy(
        update={"allowed_search_tools": ["web_search"]})})


@pytest.fixture
def backends(monkeypatch):
    called = []

    def make(tool):
        def backend(query, c, n):
            called.append(tool)
            return [SearchResult(url=f"https://{tool}.example.com/{query}", content="text",
                                 source_tool=tool, backend="fake", query=query)]
        return backend

    for tool in guard.SEARCH_TOOLS:
        monkeypatch.setitem(guard.BACKENDS, tool, make(tool))
    return called


def ctx(budgets, tracer=None):
    return guard.ToolContext(run_id="r", claim_id="c1", role="supporter",
                             claim_date=date(2024, 5, 1), tracer=tracer, budgets=budgets)


def events(tracer, name):
    return [e for e in map(json.loads, tracer.path.read_text().splitlines())
            if e["event"] == name]


def test_default_allows_all_three_tools():
    assert set(load_budgets().tools.allowed_search_tools) == guard.SEARCH_TOOLS


def test_default_budgets_leave_tools_alone(backends, tmp_path):
    tracer = Tracer(tmp_path / "t.jsonl")
    c = ctx(load_budgets(), tracer)
    for tool in ("web_search", "wikipedia_search", "scholar_search"):
        guard.search(tool, "q", c.as_role("supporter", round_=1 + len(backends)))
    assert backends == ["web_search", "wikipedia_search", "scholar_search"]
    assert not events(tracer, "rerouted")


@pytest.mark.parametrize("tool", ["wikipedia_search", "scholar_search"])
def test_disallowed_tool_runs_as_web_search(backends, tmp_path, tool):
    tracer = Tracer(tmp_path / "t.jsonl")
    c = ctx(scored_budgets(), tracer)
    results = guard.search(tool, "some query", c)
    assert backends == ["web_search"]  # the asked-for backend was never called
    assert [r.source_tool for r in results] == ["web_search"]
    (ev,) = events(tracer, "rerouted")
    assert ev["data"]["tool"] == tool and ev["data"]["to"] == "web_search"
    assert ev["data"]["query"] == "some query"
    # the search that ran is logged as web_search
    assert [e["data"]["tool"] for e in events(tracer, "tool_call")] == ["web_search"]


def test_rerouted_search_still_uses_the_budget(backends):
    c = ctx(scored_budgets())
    guard.search("wikipedia_search", "one", c)
    guard.search("scholar_search", "two", c)
    with pytest.raises(guard.BudgetExceeded):  # 2 searches per agent per round
        guard.search("web_search", "three", c)


def test_reroute_does_not_bypass_permissions(backends):
    c = ctx(scored_budgets())
    c.role = "evidence_reader"  # may use no search tool
    with pytest.raises(guard.ToolPermissionError):
        guard.search("wikipedia_search", "q", c)
    assert backends == []
