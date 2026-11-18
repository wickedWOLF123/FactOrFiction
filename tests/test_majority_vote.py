"""Offline tests for the majority-vote baseline (fake LLM client + fake search backend)."""

import json
import re
import threading
import time
from collections import Counter
from datetime import date
from types import SimpleNamespace

import pytest

from src import llm
from src.baselines import majority_vote
from src.baselines.majority_vote import run_majority_vote
from src.baselines.single_agent import PlanOutput, ReadOutput, VerdictOutput
from src.config import load_budgets
from src.schemas import Claim, ReaderQuote, SearchQuery, SearchResult
from src.tools import guard
from src.tracing import Tracer

CLAIM = Claim(post_id="p", text="Sean Connery refused an Apple ad in a letter to Steve Jobs.",
              original_span="x", claim_date=date(2020, 10, 31), rank=0, claim_id="clm1")


def Q(query):
    return SearchQuery(tool="web_search", query=query, purpose="p")


def ctx(tracer=None):
    return guard.ToolContext(run_id="run1", claim_id="clm1", role="supporter",
                             claim_date=CLAIM.claim_date, tracer=tracer,
                             budgets=load_budgets())


@pytest.fixture
def fake(monkeypatch):
    """A fake model. Voters run in threads, so a voter is told apart by the order of its plan
    call (every voter makes exactly one, first): voter k answers with labels[k], or raises if
    k is in `crash`. The fake search backend answers q<N> with a page unique to that query."""
    def install(labels=("Refuted", "Refuted", "Supported"), *, tokens=(100, 20), crash=()):
        threads: dict[int, int] = {}
        counter = iter(range(100))
        lock = threading.Lock()
        calls = []

        def which(fmt) -> int:
            with lock:  # a pool thread can run a later voter after an earlier one: rebind
                if fmt is PlanOutput:
                    threads[threading.get_ident()] = next(counter)
                return threads[threading.get_ident()]

        def parse(**kw):
            fmt, text = kw["text_format"], kw["input"]
            k = which(fmt)
            calls.append(kw)
            if k in crash and fmt is PlanOutput:
                raise RuntimeError(f"voter {k} down")
            if fmt is PlanOutput:
                parsed = PlanOutput(queries=[Q("q1"), Q("q2")])
            elif fmt is ReadOutput:
                r = int(re.search(r"Round (\d+) of", text).group(1))
                m = re.search(r'<source id="1"[^>]*>\n(.*?)\n</source>', text, re.S)
                parsed = ReadOutput(
                    quotes=[ReaderQuote(source_id=1, quote=m.group(1).split("\n")[0],
                                        stance="refutes", note="n")] if m else [],
                    enough=False, next_queries=[Q(f"q{2 * r + 1}"), Q(f"q{2 * r + 2}")])
            else:
                ids = re.findall(r'<evidence id="(ev_[0-9a-f]+)"', text)
                parsed = VerdictOutput(reasoning=f"voter {k}", label=labels[k],
                                       confidence=60 + 10 * k, key_evidence_ids=ids[:1])
            return SimpleNamespace(id="r", status="completed", output_parsed=parsed,
                                   usage=SimpleNamespace(input_tokens=tokens[0],
                                                         output_tokens=tokens[1]))

        def backend(query, c, n):
            return [SearchResult(url=f"https://{query}.example.com/a",
                                 content=f"Evidence for {query}. Second sentence.",
                                 source_tool="web_search", backend="fake", query=query)]

        monkeypatch.setattr(llm, "get_client",
                            lambda: SimpleNamespace(responses=SimpleNamespace(parse=parse)))
        monkeypatch.setitem(guard.BACKENDS, "web_search", backend)
        return calls
    return install


def events(tracer, name=None):
    rows = [json.loads(line) for line in tracer.path.read_text().splitlines()]
    return [e for e in rows if name is None or e["event"] == name]


# ------------------------------------------------------------------ budgets


def test_voters_search_3_3_2_each_with_own_budget_and_seen_pages(fake, tmp_path):
    fake()
    tracer = Tracer(tmp_path / "t.jsonl")
    r = run_majority_vote(CLAIM, ctx(tracer))
    per_voter = Counter(e["run_id"] for e in events(tracer, "tool_call")
                        if e["agent"] == "single_agent")
    assert sorted(per_voter.values()) == [2, 3, 3] and set(per_voter) == {
        "run1-v1", "run1-v2", "run1-v3"}
    assert r.searches == 8 and [v.searches for v in r.votes] == [3, 3, 2]
    # all three voters read the same q1 page: seen_urls is not shared between voters
    q1_reads = [e for e in events(tracer, "evidence_read") if e["data"]["n_kept"]]
    assert len({e["run_id"] for e in q1_reads}) == 3


def test_each_voter_has_its_own_search_budget_object(fake, monkeypatch):
    fake()
    seen = []
    real = majority_vote.run_single_agent

    def spy(claim, c, **kw):
        seen.append((c.budget, c.seen_urls, kw["max_searches"], kw["meter"]))
        return real(claim, c, **kw)
    monkeypatch.setattr(majority_vote, "run_single_agent", spy)
    template = ctx()
    run_majority_vote(CLAIM, template)
    assert sorted(s[2] for s in seen) == [2, 3, 3]
    assert len({id(s[0]) for s in seen}) == 3 and len({id(s[1]) for s in seen}) == 3
    assert all(s[0] is not template.budget and s[1] is not template.seen_urls for s in seen)


def test_voter_token_cap_is_20k_and_every_call_counts_for_the_claim(fake):
    # plan + read = 2 x 11000 = 22000 > 20000 after round 1: each voter stops on its own cap
    # (the claim's 60K would not have stopped it)
    calls = fake(tokens=(9000, 2000))
    claim_meter = llm.TokenMeter()
    parent = llm.TokenMeter()
    claim_meter.parent = parent
    r = run_majority_vote(CLAIM, ctx(), meter=claim_meter)
    assert [v.stop_reason for v in r.votes] == ["token_budget"] * 3
    assert all(v.tokens == 3 * 11000 for v in r.votes)  # plan + read + verdict
    assert claim_meter.total == r.tokens == len(calls) * 11000 == 9 * 11000
    assert r.llm_calls == 9 and parent.total == claim_meter.total  # threads count too


def test_the_budget_template_is_not_changed(fake):
    fake()
    c = ctx()
    run_majority_vote(CLAIM, c)
    assert c.budgets.debate.max_tokens_per_claim == 60000


def test_voters_share_the_claims_clock(fake, monkeypatch):
    fake()
    starts = []
    real = majority_vote.run_single_agent
    monkeypatch.setattr(majority_vote, "run_single_agent",
                        lambda claim, c, **kw: starts.append(kw["started"]) or real(claim, c, **kw))
    t = time.perf_counter() - 1000  # the claim began 1000 s ago
    r = run_majority_vote(CLAIM, ctx(), started=t)
    assert starts == [t, t, t]  # one start time for all voters
    assert [v.stop_reason for v in r.votes] == ["time_budget"] * 3


def test_default_clock_starts_once_for_all_voters(fake, monkeypatch):
    fake()
    starts = []
    real = majority_vote.run_single_agent
    monkeypatch.setattr(majority_vote, "run_single_agent",
                        lambda claim, c, **kw: starts.append(kw["started"]) or real(claim, c, **kw))
    run_majority_vote(CLAIM, ctx())
    assert len(set(starts)) == 1


# ------------------------------------------------------------------ vote rules


def test_two_of_three_wins_with_mean_confidence_and_winners_evidence(fake):
    fake(labels=("Refuted", "Supported", "Refuted"))
    r = run_majority_vote(CLAIM, ctx())
    winners = [v for v in r.votes if v.label == "Refuted"]
    assert len(winners) == 2
    assert (r.label, r.decided_by, r.rule) == ("Refuted", "llm", None)
    assert r.confidence == round(sum(v.confidence for v in winners) / 2)
    assert r.key_evidence_ids == [i for v in winners for i in v.key_evidence_ids]
    loser = next(v for v in r.votes if v.label == "Supported")
    assert not set(loser.key_evidence_ids) & set(r.key_evidence_ids)
    known = {e.evidence_id for e in r.evidence}
    assert set(r.key_evidence_ids) <= known  # the voters' evidence is all in the result
    assert set(loser.key_evidence_ids) <= known  # ...the loser's too, just not as key evidence
    assert r.reasoning.startswith("voter ")


def test_unanimous_vote(fake):
    fake(labels=("Supported",) * 3)
    r = run_majority_vote(CLAIM, ctx())
    assert (r.label, len(r.key_evidence_ids)) == ("Supported", 3)


def test_three_way_split_is_not_enough_evidence_and_logged(fake, tmp_path):
    fake(labels=("Supported", "Refuted", "Conflicting Evidence/Cherrypicking"))
    tracer = Tracer(tmp_path / "t.jsonl")
    r = run_majority_vote(CLAIM, ctx(tracer))
    assert (r.label, r.decided_by, r.rule, r.confidence) == \
        ("Not Enough Evidence", "rule", "vote_split", 0)
    assert r.key_evidence_ids == [] and "No majority" in r.reasoning
    (split,) = events(tracer, "vote_split")
    assert sorted(split["data"]["labels"]) == sorted(
        ["Supported", "Refuted", "Conflicting Evidence/Cherrypicking"])


def test_a_failed_voter_is_left_out_and_logged(fake, tmp_path):
    fake(labels=("Refuted", "Refuted", "Refuted"), crash={1})
    tracer = Tracer(tmp_path / "t.jsonl")
    r = run_majority_vote(CLAIM, ctx(tracer))
    failed = [v for v in r.votes if v.failed]
    assert len(failed) == 1 and failed[0].label is None and "down" in failed[0].error
    assert (r.label, r.decided_by) == ("Refuted", "llm")  # the two others still agree
    assert len(events(tracer, "voter_failed")) == 1
    assert "voter" in r.error


def test_a_failed_voter_does_not_vote_so_the_other_two_can_still_win(fake):
    fake(labels=("Refuted", "Supported", "Supported"), crash={0})
    r = run_majority_vote(CLAIM, ctx())
    assert sum(v.failed for v in r.votes) == 1
    assert (r.label, r.rule) == ("Supported", None)


def test_two_voters_left_that_disagree_is_a_split(fake):
    fake(labels=("Refuted", "Supported", "Refuted"), crash={0})
    r = run_majority_vote(CLAIM, ctx())
    assert sum(v.failed for v in r.votes) == 1
    assert (r.label, r.rule) == ("Not Enough Evidence", "vote_split")


def test_one_voter_left_is_not_a_majority(fake):
    fake(labels=("Refuted",) * 3, crash={0, 2})
    r = run_majority_vote(CLAIM, ctx())
    assert sum(v.failed for v in r.votes) == 2
    assert (r.label, r.rule) == ("Not Enough Evidence", "vote_split")


def test_all_voters_failed(fake):
    fake(crash={0, 1, 2})
    r = run_majority_vote(CLAIM, ctx())
    assert all(v.failed for v in r.votes)
    assert (r.label, r.decided_by, r.rule, r.stop_reason) == \
        ("Not Enough Evidence", "rule", "all_voters_failed", "error")
    assert r.key_evidence_ids == []


def test_a_voter_thread_that_raises_is_left_out(fake, monkeypatch, tmp_path):
    fake(labels=("Refuted",) * 3)
    real = majority_vote.run_single_agent

    def flaky(claim, c, **kw):
        if c.run_id.endswith("-v2"):
            raise RuntimeError("thread blew up")
        return real(claim, c, **kw)
    monkeypatch.setattr(majority_vote, "run_single_agent", flaky)
    tracer = Tracer(tmp_path / "t.jsonl")
    r = run_majority_vote(CLAIM, ctx(tracer))
    assert [v.failed for v in r.votes] == [False, True, False]
    assert r.label == "Refuted" and "thread blew up" in r.error
    assert [e["data"]["voter"] for e in events(tracer, "voter_failed")] == [2]


def test_result_has_the_single_agent_shape_plus_votes(fake):
    from src.baselines.single_agent import SingleAgentResult
    fake()
    r = run_majority_vote(CLAIM, ctx())
    assert isinstance(r, SingleAgentResult) and len(r.votes) == 3
    again = type(r).model_validate(json.loads(r.model_dump_json()))
    assert again.label == r.label
    assert all("gold" not in v for v in json.loads(r.model_dump_json())["votes"])
