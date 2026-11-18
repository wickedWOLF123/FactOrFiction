"""Offline tests for the No-Skeptic ablation (fake LLM client + fake search backend)."""

import json
import re
import time
from collections import Counter
from datetime import date
from types import SimpleNamespace

import pytest

from src import llm
from src.baselines import no_skeptic
from src.baselines.no_skeptic import run_no_skeptic
from src.config import load_budgets
from src.schemas import (
    Claim,
    DebaterTurn,
    EvidenceReview,
    LabelWeights,
    MainClaimDecision,
    MainJudgeOutput,
    ReaderOutput,
    ReaderQuote,
    SearchQuery,
    SearchResult,
    SubJudgeOutput,
)
from src.tools import guard
from src.tracing import Tracer

CLAIM = Claim(post_id="p", text="Sean Connery refused an Apple ad in a letter to Steve Jobs.",
              original_span="x", claim_date=date(2020, 10, 31), rank=0, claim_id="clm1")


def Q(query):
    return SearchQuery(tool="web_search", query=query, purpose="p")


def ctx(tracer=None, tokens=None):
    b = load_budgets()
    if tokens is not None:
        b = b.model_copy(update={"debate": b.debate.model_copy(
            update={"max_tokens_per_claim": tokens})})
    return guard.ToolContext(run_id="run1", claim_id="clm1", role="supporter",
                             claim_date=CLAIM.claim_date, tracer=tracer, budgets=b)


def turn(n_queries=6, concede=False):
    """A Supporter turn that asks for `n_queries` searches (more than it is allowed)."""
    def step(round_):
        return DebaterTurn(argument="arg", concede=concede, targets=[],
                           queries=[Q(f"s{round_}x{i}") for i in range(n_queries)])
    return step


@pytest.fixture
def fake(monkeypatch):
    """A fake model for every agent. `plan` maps a round number to a function that builds the
    Supporter's turn; `fail` maps an agent name to the rounds/steps that raise."""
    def install(*, plan=None, empty=(), fail=(), tokens=(100, 20)):
        plan = plan or {}
        calls = []

        def parse(**kw):
            fmt, text = kw["text_format"], kw["input"]
            calls.append(kw)
            if fmt.__name__ in fail:
                raise RuntimeError(f"{fmt.__name__} down")
            if fmt is DebaterTurn:
                if "closing statement" in text:
                    round_ = 0
                else:
                    round_ = int(text.split("round ")[1].split(" of")[0])
                parsed = plan.get(round_, turn())(round_)
                if round_ == 0:
                    parsed = parsed.model_copy(update={"queries": []})
            elif fmt is ReaderOutput:
                shown = re.findall(r'<source id="(\d+)"[^>]*>\n(.*?)\n</source>', text, re.S)
                parsed = ReaderOutput(quotes=[  # quote the first line of every source
                    ReaderQuote(source_id=int(i), quote=body.split("\n")[0],
                                stance="supports", note="n") for i, body in shown])
            elif fmt is SubJudgeOutput:
                ids = [x.split('"')[0] for x in text.split('<evidence id="')[1:]]
                parsed = SubJudgeOutput(
                    evidence_review=[EvidenceReview(evidence_id=i, relevance="direct",
                                                    stance="supports", reliability="reliable",
                                                    note="n") for i in ids],
                    stronger_side="supporter", reasoning=f"[{ids[0]}]",
                    label_weights=LabelWeights(supported=85, refuted=5, not_enough_evidence=5,
                                               conflicting_evidence_cherrypicking=5),
                    key_evidence_ids=ids[:1])
            else:  # MainJudgeOutput
                parsed = MainJudgeOutput(cross_claim_findings=[], decisions=[MainClaimDecision(
                    claim_number=1, stronger_side="supporter", reasoning="See [E1].",
                    label="Supported", confidence=90, key_evidence_refs=["E1"])])
            return SimpleNamespace(id="r", status="completed", output_parsed=parsed,
                                   usage=SimpleNamespace(input_tokens=tokens[0],
                                                         output_tokens=tokens[1]))

        def backend(query, c, n):
            if any(query.startswith(p) for p in empty):
                return []
            return [SearchResult(url=f"https://{query}.example.com/a",
                                 content=f"Page about {query}. More text.",
                                 source_tool="web_search", backend="fake", query=query)]

        monkeypatch.setattr(llm, "get_client",
                            lambda: SimpleNamespace(responses=SimpleNamespace(parse=parse)))
        monkeypatch.setitem(guard.BACKENDS, "web_search", backend)
        return calls
    return install


def events(tracer, name=None):
    rows = [json.loads(line) for line in tracer.path.read_text().splitlines()]
    return [e for e in rows if name is None or e["event"] == name]


def formats(calls):
    return [c["text_format"].__name__ for c in calls]


# ------------------------------------------------------------------ no Skeptic, 8 searches


def test_only_the_supporter_argues_and_each_judge_is_called_once(fake):
    calls = fake()
    r = run_no_skeptic(CLAIM, ctx())
    debater = [c for c in calls if c["text_format"] is DebaterTurn]
    assert len(debater) == 3  # opening, rebuttal, closing
    assert all("You are the Supporter" in c["instructions"] for c in debater)
    assert {t.side for t in r.debate.turns} == {"supporter"}
    assert [t.phase for t in r.debate.turns] == ["opening", "rebuttal", "closing"]
    assert formats(calls).count("SubJudgeOutput") == 1
    assert formats(calls).count("MainJudgeOutput") == 1
    assert (r.verdict.label, r.verdict.decided_by) == ("Supported", "llm")
    assert r.sub_verdict.top_label == "Supported" and r.debate.stop_reason == "max_rounds"


def test_at_most_4_searches_per_round_and_8_in_total(fake, tmp_path):
    fake()  # the Supporter asks for 6 searches each round
    tracer = Tracer(tmp_path / "t.jsonl")
    r = run_no_skeptic(CLAIM, ctx(tracer))
    searches = events(tracer, "tool_call")
    assert Counter(e["data"]["round"] for e in searches) == {1: 4, 2: 4}
    assert {e["agent"] for e in searches} == {"supporter"}
    assert r.searches == 8 and r.debate.rounds_completed == 2
    assert [t.n_evidence_found for t in r.debate.turns] == [4, 4, 0]
    assert len(r.debate.evidence) == 8


def test_search_budget_is_per_claim_not_shared_with_the_caller(fake):
    fake()
    c = ctx()
    run_no_skeptic(CLAIM, c)
    assert sum(c.budget.used.values()) == 0 and c.budget.per_agent_per_round == 2


def test_evidence_is_not_saved_to_a_shared_store(fake, monkeypatch):
    fake()
    stores = []
    real = no_skeptic.search_and_read
    monkeypatch.setattr(no_skeptic, "search_and_read",
                        lambda *a, **kw: stores.append(kw["store"]) or real(*a, **kw))
    run_no_skeptic(CLAIM, ctx())
    assert stores == [None, None]


def test_prompt_still_mentions_a_skeptic_and_it_is_logged_once(fake, tmp_path):
    calls = fake()
    tracer = Tracer(tmp_path / "t.jsonl")
    run_no_skeptic(CLAIM, ctx(tracer))
    (e,) = events(tracer, "prompt_mentions_skeptic")
    assert e["data"]["mentions_skeptic"] is True
    first = next(c for c in calls if c["text_format"] is DebaterTurn)
    assert "Skeptic" in first["instructions"]


def test_every_call_including_both_judges_counts_on_the_claim_meter(fake):
    calls = fake(tokens=(100, 20))
    parent = llm.TokenMeter()
    meter = llm.TokenMeter(parent=parent)
    r = run_no_skeptic(CLAIM, ctx(), meter=meter)
    # 3 Supporter turns + 2 Reader calls (one per search round) + sub-judge + main judge
    assert r.llm_calls == meter.calls == len(calls) == 7
    assert meter.total == parent.total == r.tokens == len(calls) * 120
    assert {"SubJudgeOutput", "MainJudgeOutput"} <= set(formats(calls))


# ------------------------------------------------------------------ team stop rules


def test_no_evidence_in_round_1_stops_without_a_second_round(fake):
    calls = fake(empty=("s1",))
    r = run_no_skeptic(CLAIM, ctx())
    assert (r.debate.stop_reason, r.debate.rounds_completed) == ("no_evidence", 1)
    assert formats(calls).count("DebaterTurn") == 1  # no rebuttal, no closing
    assert "SubJudgeOutput" not in formats(calls) and "MainJudgeOutput" not in formats(calls)
    assert (r.verdict.label, r.verdict.decided_by) == ("Not Enough Evidence", "rule")


def test_a_concession_in_round_2_stops_before_its_searches(fake, tmp_path):
    calls = fake(plan={2: turn(concede=True)})
    tracer = Tracer(tmp_path / "t.jsonl")
    r = run_no_skeptic(CLAIM, ctx(tracer))
    assert (r.debate.stop_reason, r.debate.rounds_completed) == ("concede", 1)
    assert r.searches == 4 and formats(calls).count("DebaterTurn") == 2  # no closing turn
    assert r.debate.turns[-1].concede


def test_a_concession_in_round_1_is_ignored(fake):
    fake(plan={1: turn(concede=True)})
    r = run_no_skeptic(CLAIM, ctx())
    assert r.debate.stop_reason == "max_rounds" and not r.debate.turns[0].concede
    assert r.searches == 8 and r.debate.rounds_completed == 2  # round 1 still searched


def test_token_limit_is_checked_after_round_1_only(fake, tmp_path):
    # round 1 = Supporter turn + Reader call = 2 x 120 = 240 tokens > 200: stop before round 2
    calls = fake()
    tracer = Tracer(tmp_path / "t.jsonl")
    r = run_no_skeptic(CLAIM, ctx(tracer, tokens=200))
    assert (r.debate.stop_reason, r.debate.rounds_completed) == ("token_budget", 1)
    assert r.searches == 4 and formats(calls).count("DebaterTurn") == 1
    assert [t.phase for t in r.debate.turns] == ["opening"]  # to the judges, no closing turn
    assert len(events(tracer, "budget_hit")) == 1
    assert (r.verdict.label, r.verdict.decided_by) == ("Supported", "llm")  # judges still run


def test_time_limit_is_checked_after_round_1(fake):
    fake()
    r = run_no_skeptic(CLAIM, ctx(), started=time.perf_counter() - 1000)
    assert (r.debate.stop_reason, r.debate.rounds_completed) == ("time_budget", 1)


def test_the_last_round_is_never_cut_by_the_limit(fake):
    fake()
    r = run_no_skeptic(CLAIM, ctx(tokens=200), rounds=1)
    assert r.debate.stop_reason == "max_rounds" and r.debate.turns[-1].phase == "closing"


# ------------------------------------------------------------------ recovery


def test_a_failing_debater_still_gets_judged_on_what_was_found(fake, tmp_path, monkeypatch):
    fake()
    real = no_skeptic.debater_turn

    def flaky(side, claim, **kw):
        if kw["round"] == 2:
            raise RuntimeError("debater down")
        return real(side, claim, **kw)
    monkeypatch.setattr(no_skeptic, "debater_turn", flaky)
    tracer = Tracer(tmp_path / "t.jsonl")
    r = run_no_skeptic(CLAIM, ctx(tracer))
    assert r.debate.stop_reason == "error" and r.debate.rounds_completed == 1
    assert "debater down" in r.error and len(r.debate.evidence) == 4
    assert r.verdict.label == "Supported" and events(tracer, "no_skeptic_failed")


def test_a_failing_sub_judge_becomes_a_no_evidence_rule_verdict(fake, tmp_path):
    fake(fail=("SubJudgeOutput",))
    tracer = Tracer(tmp_path / "t.jsonl")
    r = run_no_skeptic(CLAIM, ctx(tracer))
    assert r.debate.stop_reason == "error" and r.debate.evidence == []
    assert (r.verdict.label, r.verdict.decided_by) == ("Not Enough Evidence", "rule")
    assert "sub_judge" in r.error and events(tracer, "sub_judge_failed")


def test_a_failing_main_judge_falls_back_to_the_sub_judge(fake):
    fake(fail=("MainJudgeOutput",))
    r = run_no_skeptic(CLAIM, ctx())
    assert (r.verdict.label, r.verdict.decided_by) == ("Supported", "fallback")
