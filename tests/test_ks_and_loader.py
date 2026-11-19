"""Offline tests: knowledge-store two-stage search, embeddings cache, S2 throttle, AVeriTeC loader.

tests/fixtures/ks/0.json is real AVeriTeC data for dev claim 0 ("In a letter to Steve Jobs, Sean
Connery refused to appear in an apple commercial."): the top sentences AVeriTeC's baseline
retrieved from that claim's knowledge store, grouped back into pages, plus one Snopes page.
"""

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.eval import averitec
from src.tools import embeddings, guard, ks_retrieval, search

FIXTURES = Path(__file__).parent / "fixtures"


def fake_embedder(texts, is_query):
    """Bag-of-letters vectors: deterministic, no model download."""
    out = []
    for t in texts:
        v = [0.0] * 26
        for ch in t.lower():
            if "a" <= ch <= "z":
                v[ord(ch) - 97] += 1
        n = sum(x * x for x in v) ** 0.5 or 1
        out.append([x / n for x in v])
    return out


# ------------------------------------------------------------------ windows + merging


def test_windows_overlap_and_cover_tail():
    sents = [f"s{i}." for i in range(8)]
    wins = ks_retrieval.make_windows(sents, page=0)
    assert [(w.start, w.end) for w in wins] == [(0, 3), (2, 5), (4, 7), (5, 8)]
    assert ks_retrieval.make_windows(["only one."], 0)[0].text == "only one."


def test_merge_joins_overlaps_and_marks_gaps():
    sents = [f"S{i}." for i in range(10)]
    W = ks_retrieval.Window
    out = ks_retrieval._merge([W(0, 0, 3, ""), W(0, 2, 5, ""), W(0, 8, 10, "")], sents)
    assert out == "S0. S1. S2. S3. S4.\n[...]\nS8. S9."


# ------------------------------------------------------------------ two-stage search


def _pages():
    return search._load_ks(str(FIXTURES / "ks" / "0.json"))


@pytest.mark.parametrize("embedder", [None, fake_embedder])
def test_search_pages_real_claim(embedder):
    res = ks_retrieval.search_pages("Sean Connery letter Steve Jobs fake", _pages(),
                                    max_results=3, embedder=embedder)
    assert 1 <= len(res) <= 3
    assert all(r.backend == "knowledge_store" and r.content for r in res)
    joined = " ".join(r.content for r in res).lower()
    assert "connery" in joined and ("fake" in joined or "fictional" in joined)
    assert len({r.url for r in res}) == len(res)  # one result per page


def test_search_pages_no_match():
    assert ks_retrieval.search_pages("zzzz qqqq", _pages(), max_results=3, embedder=None) == []


def test_guard_local_search_end_to_end(monkeypatch):
    monkeypatch.setenv("LOCAL_SEARCH", "true")
    monkeypatch.setenv("AVERITEC_KS_DIR", str(FIXTURES / "ks"))
    monkeypatch.setenv("KS_EMBEDDINGS", "none")
    ctx = guard.ToolContext(run_id="r", claim_id="c", role="skeptic",
                            claim_date=date(2020, 10, 31), ks_claim_id=0)
    res = guard.search("web_search", "Sean Connery Steve Jobs letter fake", ctx)
    assert res and all("snopes" not in r.url for r in res)  # blocklist still applies


# ------------------------------------------------------------------ embeddings cache


def test_embedding_cache_hits(monkeypatch, tmp_path):
    monkeypatch.setenv("EMBED_CACHE", str(tmp_path / "e.db"))
    calls = []

    def raw(texts, be):
        calls.append(list(texts))
        return fake_embedder(texts, False)
    monkeypatch.setattr(embeddings, "_embed_raw", raw)
    a = embeddings.embed(["hello world", "foo"], be="openai")
    b = embeddings.embed(["foo", "hello world", "new"], be="openai")
    assert calls == [["hello world", "foo"], ["new"]]  # second call only embeds the new text
    assert a[0] == pytest.approx(b[1], abs=1e-6)  # cache stores float32
    assert abs(sum(x * x for x in a[0]) - 1) < 1e-5


def test_many_threads_make_one_model_and_one_cache_connection(monkeypatch, tmp_path):
    """Workers that call embed() at the same time must not each build their own model and
    SQLite connection (that made 'database is locked' errors in scored runs)."""
    monkeypatch.setenv("EMBED_CACHE", str(tmp_path / "e.db"))
    made = {"models": 0, "caches": 0}

    class FakeModel:
        def __init__(self, name):
            made["models"] += 1
            time.sleep(0.05)  # a slow load, so racing threads overlap

        def encode(self, texts, **kw):
            return fake_embedder(texts, False)

    class CountingCache(embeddings._Cache):
        def __init__(self, path):
            made["caches"] += 1
            time.sleep(0.05)
            super().__init__(path)

    monkeypatch.setitem(sys.modules, "sentence_transformers",
                        SimpleNamespace(SentenceTransformer=FakeModel))
    monkeypatch.setattr(embeddings, "_Cache", CountingCache)
    embeddings._st_model.cache_clear()
    embeddings._cache.cache_clear()
    try:
        start = threading.Barrier(12)

        def work(i):
            start.wait()
            return embeddings.embed([f"text {i % 4}", f"other {i}"], be="local")

        with ThreadPoolExecutor(max_workers=12) as pool:
            out = list(pool.map(work, range(12)))
        assert made == {"models": 1, "caches": 1}
        assert all(len(vecs) == 2 for vecs in out)
        assert out[0][0] == pytest.approx(out[4][0], abs=1e-6)  # same text, same vector
    finally:
        embeddings._st_model.cache_clear()
        embeddings._cache.cache_clear()  # drop the connection to the temporary database


def test_embeddings_none_backend_raises():
    with pytest.raises(ValueError):
        embeddings.embed(["x"], be="none")


# ------------------------------------------------------------------ Semantic Scholar throttle


def test_s2_throttle_spaces_calls(monkeypatch):
    clock = {"t": 100.0}
    sleeps = []
    monkeypatch.setattr(search.time, "monotonic", lambda: clock["t"])

    def fake_sleep(s):
        sleeps.append(round(s, 2))
        clock["t"] += s
    monkeypatch.setattr(search.time, "sleep", fake_sleep)
    th = search._Throttle(1.1)
    th.wait()
    th.wait()
    clock["t"] += 5
    th.wait()
    assert sleeps == [1.1]


# ------------------------------------------------------------------ AVeriTeC loader


def _rows():
    labels = ["Refuted"] * 61 + ["Supported"] * 24 + ["Not Enough Evidence"] * 7 + \
             ["Conflicting Evidence/Cherrypicking"] * 8
    return [{"claim": f"claim {i}", "label": lab, "claim_date": "31-10-2020",
             "justification": "j", "questions": [], "original_claim_url": "https://fc.org/x",
             "speaker": "someone"} for i, lab in enumerate(labels)]


def test_parse_claim_date():
    assert averitec.parse_claim_date("31-10-2020") == date(2020, 10, 31)
    assert averitec.parse_claim_date("1-2-2021") == date(2021, 2, 1)
    assert averitec.parse_claim_date(None) is None


def test_subset_is_stratified_deterministic_and_keeps_original_index():
    rows = _rows()
    a = averitec.stratified_subset(rows, 20, seed=0)
    assert a == averitec.stratified_subset(rows, 20, seed=0)
    assert a != averitec.stratified_subset(rows, 20, seed=1)
    counts = {lab: sum(rows[i]["label"] == lab for i in a) for lab in averitec.LABELS}
    assert sum(counts.values()) == 20 and all(c >= 1 for c in counts.values())
    assert max(a) > 20  # original indices, not renumbered 0..19
    floor = averitec.stratified_subset(rows, 20, seed=0, min_per_label=4)
    assert all(sum(rows[i]["label"] == lab for i in floor) >= 4 for lab in averitec.LABELS)


def test_load_averitec_separates_gold(tmp_path):
    rows = _rows()
    dev = tmp_path / "dev.json"
    dev.write_text(json.dumps(rows))
    sub = tmp_path / "subset.json"
    items = averitec.load_averitec(dev, sub, n=10, seed=0)
    assert sub.exists() and len(items) == 10
    it = items[0]
    assert it.post.ks_claim_id == it.ks_claim_id and it.post.text == rows[it.ks_claim_id]["claim"]
    assert it.post.claim_date == date(2020, 10, 31) and it.post.source == "averitec"
    dumped = it.post.model_dump_json()
    assert "fc.org" not in dumped and "Refuted" not in dumped and "someone" not in dumped
    assert it.gold.original_claim_url == "https://fc.org/x"
    # reloading uses the frozen subset, not a new sample
    again = averitec.load_averitec(dev, sub, n=10, seed=99)
    assert [x.ks_claim_id for x in again] == [x.ks_claim_id for x in items]
