"""Offline tests for the single agent's forced-budget mode (fake LLM client + fake search)."""

import json
import re
from datetime import date
from types import SimpleNamespace

import pytest

from src import llm
from src.baselines import single_agent as sa
from src.baselines.single_agent import (
    FORCED_SEARCH_RULES,
    REPLAN_INSTRUCTIONS,
    PlanOutput,
    ReadOutput,
    VerdictOutput,
    run_single_agent,
)
from src.config import load_budgets
from src.schemas import Claim, ReaderQuote, SearchQuery, SearchResult
from src.tools import guard
from src.tracing import Tracer

NEI = "Not Enough Evidence"
CLAIM = Claim(post_id="p", text="Sean Connery refused an Apple ad in a letter to Steve Jobs.",
              original_span="x", claim_date=date(2020, 10, 31), rank=0, claim_id="clm1")
FORCED_MARK = "Search budget for this check"


def Q(query, against=False):
    return SearchQuery(tool="web_search", query=query,
                       purpose="AGAINST: a debunk" if against else "confirm it")


def P(*queries):
    return PlanOutput(queries=list(queries))


def budgets(tokens=None):
    b = load_budgets()
    if tokens is not None:
        b = b.model_copy(update={"debate": b.debate.model_copy(
            update={"max_tokens_per_claim": tokens})})
    return b


def ctx(tracer=None, **kw):
    return guard.ToolContext(run_id="run1", claim_id="clm1", role="supporter",
                             claim_date=CLAIM.claim_date, tracer=tracer,
                             budgets=kw.pop("budgets", load_budgets()), **kw)


def reads(*, enough=False, chain=True):
    """Quote the first line of source 1 and, when `chain`, ask for q{2r+1} (for) and
    q{2r+2} (against) next (r = this round)."""
    def step(kw):
        r = int(re.search(r"Round (\d+)", kw["input"]).group(1))
        m = re.search(r'<source id="1"[^>]*>\n(.*?)\n</source>', kw["input"], re.S)
        return ReadOutput(
            quotes=[ReaderQuote(source_id=1, quote=m.group(1).split("\n")[0],
                                stance="refutes", note="n")] if m else [],
            enough=enough,
            next_queries=[Q(f"q{2 * r + 1}"), Q(f"q{2 * r + 2}", against=True)] if chain
            else [])
    return step


def verdict(label="Refuted"):
    def step(kw):
        ids = re.findall(r'<evidence id="(ev_[0-9a-f]+)"', kw["input"])
        return VerdictOutput(reasoning="thin evidence", label=label, confidence=70,
                             key_evidence_ids=ids[:1] if label != NEI else [])
    return step


@pytest.fixture
def fake(monkeypatch):
    def install(*, plan=None, read=None, final=None):
        script = {PlanOutput: list(plan or [P(Q("q1"), Q("q2", against=True))]),
                  ReadOutput: list(read or [reads()]), VerdictOutput: list(final or [verdict()])}
        calls = []

        def parse(**kw):
            calls.append(kw)
            queue = script[kw["text_format"]]
            step = queue.pop(0) if len(queue) > 1 or not callable(queue[0]) else queue[0]
            parsed = step(kw) if callable(step) else step
            return SimpleNamespace(id="r", status="completed", output_parsed=parsed,
                                   usage=SimpleNamespace(input_tokens=100, output_tokens=20))

        def backend(query, c, n):
            return [SearchResult(url=f"https://{query}.example.com/a",
                                 content=f"Evidence for {query}. Second sentence.",
                                 source_tool="web_search", backend="fake", query=query)]

        monkeypatch.setattr(llm, "get_client",
                            lambda: SimpleNamespace(responses=SimpleNamespace(parse=parse)))
        monkeypatch.setitem(guard.BACKENDS, "web_search", backend)
        monkeypatch.setattr(guard.time, "sleep", lambda s: None)
        return calls
    return install


def events(tracer, name):
    rows = [json.loads(line) for line in tracer.path.read_text().splitlines()]
    return [e for e in rows if e["event"] == name]


def kinds(calls):
    return [c["text_format"].__name__[0] for c in calls]  # P / R / V


# ------------------------------------------------------------------ forced mode


def test_forced_mode_uses_all_eight_searches_and_ignores_enough(fake, tmp_path):
    calls = fake(read=[reads(enough=True)])
    tracer = Tracer(tmp_path / "t.jsonl")
    r = run_single_agent(CLAIM, ctx(tracer), force_budget=True)
    assert (r.searches, r.rounds_completed, r.stop_reason) == (8, 4, "out_of_searches")
    assert kinds(calls) == ["P", "R", "R", "R", "R", "V"]
    assert [e["data"]["round"] for e in events(tracer, "enough_ignored")] == [1, 2, 3]
    assert r.label == "Refuted" and events(tracer, "stop")[0]["data"]["force_budget"] is True


def test_default_mode_still_stops_on_enough(fake):
    calls = fake(read=[reads(enough=True)])
    r = run_single_agent(CLAIM, ctx())
    assert (r.searches, r.stop_reason) == (2, "enough")
    assert kinds(calls) == ["P", "R", "V"]
    assert not any(FORCED_MARK in c["instructions"] or "AGAINST:" in c["instructions"]
                   for c in calls)
    assert all("searches left)" not in c["input"] for c in calls)


def test_default_mode_prompts_are_exactly_the_original_ones(fake):
    calls = fake()
    r = run_single_agent(CLAIM, ctx(), force_budget=False)
    tools = sa.tool_lines(load_budgets().tools.allowed_search_tools)
    assert (r.searches, r.stop_reason) == (8, "max_rounds")
    assert kinds(calls) == ["P", "R", "R", "R", "R", "V"]
    assert calls[0]["instructions"] == sa.PLAN_INSTRUCTIONS.format(tools=tools)
    read = sa.READ_INSTRUCTIONS.format(max_quotes=load_budgets().reader.max_quotes, tools=tools)
    assert all(c["instructions"] == read for c in calls[1:5])
    assert calls[5]["instructions"] == sa.VERDICT_INSTRUCTIONS
    assert [re.search(r"Round \d+ of 4;", c["input"]) is not None for c in calls[1:5]] == \
        [True] * 4


def test_no_next_queries_triggers_one_extra_planning_call(fake, tmp_path):
    calls = fake(plan=[P(Q("q1"), Q("q2", against=True)), P(Q("q3"), Q("q4", against=True)),
                       P(Q("q5", against=True)), P(Q("q6"), Q("q7", against=True)),
                       P(Q("q8", against=True))],
                 read=[reads(chain=False)])
    tracer = Tracer(tmp_path / "t.jsonl")
    r = run_single_agent(CLAIM, ctx(tracer), force_budget=True)
    assert r.searches == 8 and r.stop_reason == "out_of_searches"
    replans = [c for c in calls[1:] if c["text_format"] is PlanOutput]
    assert len(replans) == 4 and all(c["instructions"].startswith(REPLAN_INSTRUCTIONS[:40])
                                     for c in replans)
    assert "Queries run so far: q1; q2" in replans[0]["input"]  # the queries already run
    assert "You may run up to 2 searches." in replans[0]["input"]
    assert kinds(calls) == ["P", "R", "P", "R", "P", "R", "P", "R", "P", "R", "V"]


def test_still_no_queries_after_the_extra_call_stops_with_no_queries(fake):
    calls = fake(plan=[P(Q("q1"), Q("q2", against=True)), P(Q("q1"), Q("q2"))],
                 read=[reads(chain=False)])  # the extra plan only repeats old queries
    r = run_single_agent(CLAIM, ctx(), force_budget=True)
    assert (r.searches, r.stop_reason, r.label) == (2, "no_queries", "Refuted")
    assert kinds(calls) == ["P", "R", "P", "V"]


def test_every_planning_prompt_requires_an_against_query_and_each_round_has_one(
        fake, tmp_path):
    # the reader lists two "for" queries first: the against one must still be searched
    def read_step(kw):
        r = int(re.search(r"Round (\d+)", kw["input"]).group(1))
        return ReadOutput(quotes=[], enough=False, next_queries=[
            Q(f"f{r}a"), Q(f"f{r}b"), Q(f"a{r}", against=True)])
    calls = fake(read=[read_step])
    tracer = Tracer(tmp_path / "t.jsonl")
    r = run_single_agent(CLAIM, ctx(tracer), force_budget=True)
    assert r.searches == 8
    rounds = events(tracer, "forced_round")
    assert len(rounds) == 4 and all(any(e["data"]["against"]) for e in rounds)
    assert rounds[1]["data"]["queries"] == ["f1a", "a1"]
    planning = [c for c in calls if c["text_format"] in (PlanOutput, ReadOutput)]
    assert all(FORCED_MARK in c["instructions"] and "AGAINST:" in c["instructions"]
               for c in planning)
    assert FORCED_SEARCH_RULES.format(max_searches=8) in planning[0]["instructions"]


def test_nei_before_the_budget_is_used_sends_the_agent_back_to_search(fake, tmp_path):
    calls = fake(plan=[P(Q("q1"), Q("q2", against=True)), P(),
                       P(Q("q3"), Q("q4", against=True)), P(),
                       P(Q("q5"), Q("q6", against=True)), P(),
                       P(Q("q7"), Q("q8", against=True))],
                 read=[reads(chain=False)], final=[verdict(NEI)])
    tracer = Tracer(tmp_path / "t.jsonl")
    r = run_single_agent(CLAIM, ctx(tracer), force_budget=True)
    assert (r.label, r.searches, r.stop_reason) == (NEI, 8, "out_of_searches")
    assert kinds(calls).count("V") == 4  # NEI 3x with searches left, then once at the end
    assert [e["data"]["searches_left"] for e in events(tracer, "nei_deferred")] == [6, 4, 2]
    nei_plans = [c for c in calls if c["text_format"] is PlanOutput
                 and "Not Enough Evidence: thin evidence" in c["input"]]
    assert len(nei_plans) == 3


def test_nei_stands_when_no_new_queries_come(fake, tmp_path):
    calls = fake(plan=[P(Q("q1"), Q("q2", against=True)), P(), P()],
                 read=[reads(chain=False)], final=[verdict(NEI)])
    tracer = Tracer(tmp_path / "t.jsonl")
    r = run_single_agent(CLAIM, ctx(tracer), force_budget=True)
    assert (r.label, r.searches, r.stop_reason) == (NEI, 2, "no_queries")
    assert kinds(calls) == ["P", "R", "P", "V", "P"]
    assert len(events(tracer, "nei_deferred")) == 1


def test_a_non_nei_verdict_is_not_deferred(fake):
    calls = fake(plan=[P(Q("q1"), Q("q2", against=True)), P()], read=[reads(chain=False)])
    r = run_single_agent(CLAIM, ctx(), force_budget=True)
    assert r.label == "Refuted" and kinds(calls).count("V") == 1


def test_forced_mode_keeps_the_soft_token_limit(fake, tmp_path):
    fake()
    tracer = Tracer(tmp_path / "t.jsonl")
    r = run_single_agent(CLAIM, ctx(tracer, budgets=budgets(tokens=100)), force_budget=True)
    assert (r.searches, r.stop_reason) == (2, "token_budget")
    assert events(tracer, "budget_hit")


def test_forced_quotes_still_go_through_the_word_for_word_check(fake):
    def bad_read(kw):
        out = reads()(kw)
        return out.model_copy(update={"quotes": [ReaderQuote(
            source_id=1, quote="Words that are not on the page.", stance="refutes", note="n")]})
    fake(read=[bad_read])
    r = run_single_agent(CLAIM, ctx(), force_budget=True)
    assert r.evidence == [] and r.label == NEI and r.rule == "no_evidence" and r.searches == 8
