"""Offline tests for the guard, search backends dispatch, Evidence Reader, store and pipeline."""

import json
from datetime import date
from types import SimpleNamespace

import pytest

from src import llm
from src.agents import evidence_reader
from src.config import load_budgets
from src.schemas import Claim, EvidenceQuote, ReaderOutput, ReaderQuote, SearchQuery, SearchResult
from src.tools import guard, search
from src.tools.evidence_store import EvidenceStore
from src.tools.research import search_and_read
from src.tools.text import BM25, normalize_ws, tokenize
from src.tracing import Tracer

# ------------------------------------------------------------------ helpers


def R(url, *, d=None, content="some text", backend="fake", tool="web_search", q="q"):
    return SearchResult(url=url, title=url, content=content, published_date=d,
                        source_tool=tool, backend=backend, query=q)


CLAIM_FOR_READ = Claim(post_id="p", text="A claim.", original_span="x", rank=0)


def ctx(role="supporter", round_=1, claim_date=date(2024, 5, 1), tracer=None, **kw):
    return guard.ToolContext(run_id="run1", claim_id="clm1", role=role, round=round_,
                             claim_date=claim_date, tracer=tracer, **kw)


@pytest.fixture
def fake_backend(monkeypatch):
    def install(results_by_query=None, fail_times=0, tool="web_search"):
        state = {"calls": 0}

        def backend(query, c, n):
            state["calls"] += 1
            if state["calls"] <= fail_times:
                raise ConnectionError("boom")
            return list((results_by_query or {}).get(query, []))
        monkeypatch.setitem(guard.BACKENDS, tool, backend)
        return state
    return install


@pytest.fixture
def fake_llm(monkeypatch):
    def install(parsed):
        calls = []

        def parse(**kw):
            calls.append(kw)
            return SimpleNamespace(id="r", status="completed", output_parsed=parsed,
                                   usage=SimpleNamespace(input_tokens=500, output_tokens=80))
        monkeypatch.setattr(llm, "get_client",
                            lambda: SimpleNamespace(responses=SimpleNamespace(parse=parse)))
        return calls
    return install


# ------------------------------------------------------------------ config + text


def test_budgets_load():
    b = load_budgets()
    assert b.debate.max_rounds == 2 and b.debate.searches_per_agent_per_round == 2


def test_bm25_ranks_relevant_doc_first():
    docs = [tokenize("cats sleep a lot"), tokenize("tesla shares jumped forty percent"),
            tokenize("weather today")]
    scores = BM25(docs).scores(tokenize("tesla shares"))
    assert max(range(3), key=lambda i: scores[i]) == 1


# ------------------------------------------------------------------ blocklist


@pytest.mark.parametrize("url,blocked", [
    ("https://www.snopes.com/fact-check/x", True),
    ("https://factcheck.afp.com/abc", True),
    ("https://news.politifact.com/x", True),
    ("https://www.reuters.com/fact-check/abc", True),
    ("https://www.reuters.com/world/india/abc", False),
    ("https://apnews.com/APFactCheck/xyz", True),
    ("https://apnews.com/article/xyz", False),
    ("https://notsnopes.com/x", False),
])
def test_blocklist(url, blocked):
    assert guard.is_blocked(url) is blocked


# ------------------------------------------------------------------ guard


def test_permission_denied_for_reader(fake_backend):
    fake_backend({"q": [R("https://a.com")]})
    with pytest.raises(guard.ToolPermissionError):
        guard.search("web_search", "q", ctx(role="evidence_reader"))


def test_budget_per_agent_per_round(fake_backend):
    fake_backend({"q": [R("https://a.com")]})
    c = ctx()
    guard.search("web_search", "q", c)
    guard.search("web_search", "q", c)
    with pytest.raises(guard.BudgetExceeded):
        guard.search("web_search", "q", c)
    guard.search("web_search", "q", c.as_role("skeptic"))  # other agent: own budget
    guard.search("web_search", "q", c.as_role("supporter", round_=2))  # new round


def test_filters_leakage_and_caps_results(fake_backend, tmp_path):
    fake_backend({"q": [
        R("https://www.snopes.com/fact-check/x"),
        R("https://late.com", d=date(2024, 6, 1)),
        R("https://ok1.com", d=date(2024, 4, 1)),
        R("https://ok1.com", d=date(2024, 4, 1)),  # duplicate
        R("https://undated.com"),
        R("https://ok2.com", d=date(2023, 1, 1)),
    ]})
    tracer = Tracer(tmp_path / "t.jsonl")
    out = guard.search("web_search", "q", ctx(tracer=tracer))
    assert [r.url for r in out] == ["https://ok1.com", "https://undated.com", "https://ok2.com"]
    ev = json.loads(tracer.path.read_text().splitlines()[-1])
    assert ev["event"] == "tool_call"
    assert ev["data"]["dropped"] == {"fact_check_site": 1, "after_claim_date": 1, "duplicate": 1}


def test_already_read_pages_skipped_and_slots_refilled(monkeypatch, tmp_path):
    pages = [R(f"https://p{i}.com") for i in range(8)]
    asked = []

    def backend(query, c, n):
        asked.append(n)
        return pages[:n]
    monkeypatch.setitem(guard.BACKENDS, "web_search", backend)
    tracer = Tracer(tmp_path / "t.jsonl")
    c = ctx(tracer=tracer, seen_urls={"https://p0.com", "https://p1.com"})
    out = guard.search("web_search", "q", c.as_role("skeptic"))  # set shared across roles
    assert [r.url for r in out] == ["https://p2.com", "https://p3.com", "https://p4.com"]
    assert asked == [3 + guard.OVERFETCH + 2]  # one extra result per already-read page
    ev = json.loads(tracer.path.read_text().splitlines()[-1])
    assert ev["data"]["dropped"] == {"already_read": 2}


def test_search_and_read_remembers_pages_across_turns(fake_backend, fake_llm):
    fake_backend({"q": [R("https://a.com", content="A text."),
                        R("https://b.com", content="B text.")]})
    fake_llm(ReaderOutput(quotes=[]))
    c = ctx()
    search_and_read(CLAIM_FOR_READ, [SearchQuery(tool="web_search", query="q", purpose="p")],
                    c.as_role("supporter"))
    assert c.seen_urls == {"https://a.com", "https://b.com"}
    assert guard.search("web_search", "q", c.as_role("skeptic")) == []  # nothing new left


def test_unknown_date_policy_drop(fake_backend):
    fake_backend({"q": [R("https://undated.com"), R("https://ok.com", d=date(2024, 1, 1))]})
    b = load_budgets()
    strict = b.model_copy(update={"guard": b.guard.model_copy(
        update={"unknown_date_policy": "drop"})})
    out = guard.search("web_search", "q", ctx(budgets=strict))
    assert [r.url for r in out] == ["https://ok.com"]


def test_retry_then_success(fake_backend, tmp_path, monkeypatch):
    monkeypatch.setattr(guard.time, "sleep", lambda s: None)
    state = fake_backend({"q": [R("https://a.com")]}, fail_times=1)
    tracer = Tracer(tmp_path / "t.jsonl")
    assert len(guard.search("web_search", "q", ctx(tracer=tracer))) == 1
    assert state["calls"] == 2
    events = [json.loads(x)["event"] for x in tracer.path.read_text().splitlines()]
    assert events == ["retry", "tool_call"]


def test_retry_exhausted(fake_backend, monkeypatch):
    monkeypatch.setattr(guard.time, "sleep", lambda s: None)
    fake_backend({"q": [R("https://a.com")]}, fail_times=5)
    with pytest.raises(guard.ToolFailed):
        guard.search("web_search", "q", ctx())


# ------------------------------------------------------------------ LOCAL_SEARCH dispatch


def test_local_search_uses_knowledge_store(monkeypatch, tmp_path):
    ks = tmp_path / "ks"
    ks.mkdir()
    rows = [
        {"url": "https://news.com/tesla", "url2text": ["Tesla shares rose 4% on Monday.",
                                                       "Analysts were unimpressed."]},
        {"url": "https://cats.com", "url2text": ["Cats sleep sixteen hours a day."]},
        {"url": "https://www.snopes.com/fact-check/t", "url2text": ["Tesla shares fact check."]},
    ]
    (ks / "17.json").write_text("\n".join(json.dumps(r) for r in rows))
    monkeypatch.setenv("LOCAL_SEARCH", "true")
    monkeypatch.setenv("AVERITEC_KS_DIR", str(ks))
    monkeypatch.setattr(search, "tavily_search", lambda *a, **k: pytest.fail("Tavily called"))
    out = guard.search("web_search", "tesla shares", ctx(ks_claim_id=17))
    assert out[0].url == "https://news.com/tesla" and out[0].backend == "knowledge_store"
    assert "Tesla shares rose 4%" in out[0].content
    assert all("snopes" not in r.url for r in out)  # blocklist still applies


def test_local_search_needs_claim_index(monkeypatch):
    monkeypatch.setenv("LOCAL_SEARCH", "true")
    with pytest.raises(search.SearchUnavailable):
        guard.search("web_search", "q", ctx(ks_claim_id=None))


def test_tavily_used_when_local_search_false(monkeypatch):
    monkeypatch.setenv("LOCAL_SEARCH", "false")
    seen = {}

    def fake_tavily(query, *, max_results, end_date, exclude_domains, timeout):
        seen.update(end_date=end_date, excl=exclude_domains)
        return [R("https://a.com", backend="tavily")]
    monkeypatch.setattr(search, "tavily_search", fake_tavily)
    out = guard.search("web_search", "q", ctx())
    assert out[0].backend == "tavily"
    assert seen["end_date"] == date(2024, 5, 1) and "snopes.com" in seen["excl"]


# ------------------------------------------------------------------ Evidence Reader


def test_reader_keeps_only_verbatim_quotes(fake_llm, tmp_path):
    src = [R("https://a.com", content="Tesla shares rose 4% on Monday. Nothing about cars.",
             d=date(2024, 3, 1), q="tesla shares")]
    calls = fake_llm(ReaderOutput(quotes=[
        ReaderQuote(source_id=1, quote="Tesla shares rose 4% on Monday.", stance="refutes",
                    note="4%, not 40%"),
        ReaderQuote(source_id=1, quote="Tesla shares rose 40% in a day.", stance="supports",
                    note="invented"),
        ReaderQuote(source_id=9, quote="x", stance="context", note="bad id"),
    ]))
    tracer = Tracer(tmp_path / "t.jsonl")
    ev = evidence_reader.read_sources("Tesla shares jumped 40% in one day.", src,
                                      claim_id="clm1", found_by="skeptic", round=1,
                                      tracer=tracer, run_id="run1")
    assert len(ev) == 1
    e = ev[0]
    assert (e.url, e.stance, e.found_by, e.query, e.published_date) == (
        "https://a.com", "refutes", "skeptic", "tesla shares", date(2024, 3, 1))
    assert "<source id=\"1\"" in calls[0]["input"] and calls[0]["text_format"] is ReaderOutput
    rec = json.loads(tracer.path.read_text().splitlines()[-1])
    assert rec["event"] == "evidence_read"
    assert {r["reason"] for r in rec["data"]["rejected"]} == {"not_verbatim", "bad_source_id"}


def test_reader_skips_llm_when_no_sources(fake_llm):
    calls = fake_llm(ReaderOutput(quotes=[]))
    assert evidence_reader.read_sources("c", [], claim_id="c", found_by="s", round=1) == []
    assert calls == []


def test_normalize_handles_curly_quotes():
    assert normalize_ws("He said “hi”") == normalize_ws('He said "hi"')


# ------------------------------------------------------------------ store + pipeline


def _ev(**kw):
    base = dict(claim_id="clm1", claim_text="Tesla shares jumped 40% in one day.",
                quote="Tesla shares rose 4%.", url="https://a.com", stance="refutes",
                found_by="skeptic", round=1, source_tool="web_search", backend="fake", query="q")
    return EvidenceQuote(**{**base, **kw})


def test_evidence_store_roundtrip(tmp_path):
    store = EvidenceStore(tmp_path / "e.db")
    a, b = _ev(), _ev(quote="Other quote", url="https://b.com")
    assert store.add([a, b]) == 2
    assert store.add([a]) == 0  # same id: ignored
    assert {e.evidence_id for e in store.get([a.evidence_id])} == {a.evidence_id}
    assert len(store.for_claim("  tesla SHARES jumped 40% in one day. ")) == 2
    assert store.search("tesla shares")[0].claim_id == "clm1"


def test_search_and_read_pipeline(fake_backend, fake_llm, tmp_path, monkeypatch):
    fake_backend({
        "tesla 40%": [R("https://a.com", content="Tesla shares rose 4% on Monday.")],
        "tesla stock": [R("https://a.com", content="dup"), R("https://b.com", content="")],
    })
    fake_llm(ReaderOutput(quotes=[ReaderQuote(
        source_id=1, quote="Tesla shares rose 4% on Monday.", stance="refutes", note="n")]))
    store = EvidenceStore(tmp_path / "e.db")
    claim = Claim(post_id="p", text="Tesla shares jumped 40% in one day.", original_span="x",
                  rank=0, claim_id="clm1")
    seen: set[str] = set()
    c = ctx(role="skeptic", round_=2)
    # b.com has no content -> a fetch is attempted; make it fail so the source is skipped
    def failing_fetch(url, timeout):
        raise ConnectionError("x")
    monkeypatch.setattr(search, "fetch_page", failing_fetch)
    monkeypatch.setattr(guard.time, "sleep", lambda s: None)
    ev = search_and_read(claim, [
        SearchQuery(tool="web_search", query="tesla 40%", purpose="p"),
        SearchQuery(tool="web_search", query="tesla stock", purpose="p"),
        SearchQuery(tool="web_search", query="third", purpose="over budget"),
    ], c, rebuts=["ev_opp"], seen_urls=seen, store=store)
    assert len(ev) == 1 and ev[0].rebuts == ["ev_opp"] and ev[0].round == 2
    # b.com failed to fetch but still counts as taken: it won't be tried again
    assert seen == {"https://a.com", "https://b.com"}
    assert store.get([ev[0].evidence_id])[0].found_by == "skeptic"


def test_relevant_excerpt_finds_deep_passage():
    from src.tools.text import relevant_excerpt
    filler = "The weather was mild and nothing happened. " * 300
    text = filler + "Drinking hot water does not kill the coronavirus, the WHO said. " + filler
    out = relevant_excerpt(text, "hot water kills coronavirus", 500)
    assert "Drinking hot water does not kill the coronavirus" in out and len(out) <= 600


def test_web_search_falls_back_to_wikipedia_without_tavily(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCAL_SEARCH", "false")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setattr(search, "wikipedia_search", lambda q, **kw: [
        SearchResult(url="https://en.wikipedia.org/wiki/X", content="text",
                     source_tool="wikipedia_search", backend="wikipedia", query=q)])
    tracer = Tracer(tmp_path / "t.jsonl")
    out = guard.search("web_search", "q", ctx(tracer=tracer))
    assert [r.backend for r in out] == ["wikipedia"]
    assert '"event":"fallback"' in tracer.path.read_text()

    strict = load_budgets().model_copy(update={"tools": load_budgets().tools.model_copy(
        update={"web_fallback": "none"})})
    with pytest.raises(search.SearchUnavailable):
        guard.search("web_search", "q2", ctx(budgets=strict))
