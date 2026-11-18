"""Offline tests for the single-agent baseline (fake LLM client + fake search backend)."""

import json
import re
import time
from datetime import date
from types import SimpleNamespace

import pytest

from src import llm
from src.baselines.single_agent import PlanOutput, ReadOutput, VerdictOutput, run_single_agent
from src.config import load_budgets
from src.schemas import Claim, ReaderQuote, SearchQuery, SearchResult
from src.tools import guard
from src.tracing import Tracer

CLAIM = Claim(post_id="p", text="Sean Connery refused an Apple ad in a letter to Steve Jobs.",
              original_span="x", claim_date=date(2020, 10, 31), rank=0, claim_id="clm1")


def Q(query, tool="web_search"):
    return SearchQuery(tool=tool, query=query, purpose="p")


def budgets(*, tokens=None, tools=None):
    b = load_budgets()
    if tokens is not None:
        b = b.model_copy(update={"debate": b.debate.model_copy(
            update={"max_tokens_per_claim": tokens})})
    if tools is not None:
        b = b.model_copy(update={"tools": b.tools.model_copy(
            update={"allowed_search_tools": tools})})
    return b


def ctx(tracer=None, **kw):
    return guard.ToolContext(run_id="run1", claim_id="clm1", role="supporter",
                             claim_date=CLAIM.claim_date, tracer=tracer,
                             budgets=kw.pop("budgets", load_budgets()), **kw)


def first_line_of_source_1(kw):
    m = re.search(r'<source id="1"[^>]*>\n(.*?)\n</source>', kw["input"], re.S)
    return m.group(1).split("\n")[0]


def reads(*, enough=False, chain=True, stance="supports"):
    """A scripted Reader step: quote the first line of source 1 (if any) and, when `chain`,
    ask for queries q{2r+1}, q{2r+2} next (r = this round)."""
    def step(kw):
        r = int(re.search(r"Round (\d+) of", kw["input"]).group(1))
        has_source = '<source id="1"' in kw["input"]
        return ReadOutput(
            quotes=[ReaderQuote(source_id=1, quote=first_line_of_source_1(kw), stance=stance,
                                note="n")] if has_source else [],
            enough=enough,
            next_queries=[Q(f"q{2 * r + 1}"), Q(f"q{2 * r + 2}")] if chain else [])
    return step


def verdict(label="Refuted", key=True, confidence=80):
    def step(kw):
        ids = re.findall(r'<evidence id="(ev_[0-9a-f]+)"', kw["input"])
        return VerdictOutput(reasoning="because", label=label, confidence=confidence,
                             key_evidence_ids=ids[:1] if key else ["ev_deadbeef00"])
    return step


@pytest.fixture
def fake(monkeypatch):
    """Scripted model calls per step (an output, a function of the call, or an exception to
    raise) and a fake search backend that answers q<N> with a page unique to it."""
    def install(*, plan=None, read=None, final=None, tokens=(100, 20), empty=()):
        script = {PlanOutput: list(plan if plan is not None
                                   else [PlanOutput(queries=[Q("q1"), Q("q2")])]),
                  ReadOutput: list(read or []), VerdictOutput: list(final or [])}
        calls = []

        def parse(**kw):
            calls.append(kw)
            queue = script[kw["text_format"]]  # KeyError = the agent called something else
            step = queue.pop(0) if len(queue) > 1 or not callable(queue[0]) else queue[0]
            if isinstance(step, Exception):
                raise step
            parsed = step(kw) if callable(step) else step
            return SimpleNamespace(id="r", status="completed", output_parsed=parsed,
                                   usage=SimpleNamespace(input_tokens=tokens[0],
                                                         output_tokens=tokens[1]))

        def backend(query, c, n):
            if query in empty:
                return []
            return [SearchResult(url=f"https://{query}.example.com/a",
                                 content=f"Evidence for {query}. Second sentence.",
                                 source_tool="web_search", backend="fake", query=query)]

        monkeypatch.setattr(llm, "get_client",
                            lambda: SimpleNamespace(responses=SimpleNamespace(parse=parse)))
        monkeypatch.setitem(guard.BACKENDS, "web_search", backend)
        monkeypatch.setattr(guard.time, "sleep", lambda s: None)
        return calls
    return install


def events(tracer, name=None):
    rows = [json.loads(line) for line in tracer.path.read_text().splitlines()]
    return [e for e in rows if name is None or e["event"] == name]


# ------------------------------------------------------------------ output models


@pytest.mark.parametrize("model", [PlanOutput, ReadOutput, VerdictOutput])
def test_output_schemas_are_strict_compatible(model):
    from openai.lib._pydantic import to_strict_json_schema
    assert to_strict_json_schema(model)["additionalProperties"] is False


# ------------------------------------------------------------------ the loop


def test_four_rounds_two_searches_each_then_verdict(fake, tmp_path):
    calls = fake(read=[reads()], final=[verdict()])
    tracer = Tracer(tmp_path / "t.jsonl")
    parent = llm.TokenMeter()
    r = run_single_agent(CLAIM, ctx(tracer), meter=llm.TokenMeter(parent=parent))

    assert (r.searches, r.rounds_completed, r.stop_reason) == (8, 4, "max_rounds")
    searches = events(tracer, "tool_call")
    assert [(e["agent"], e["data"]["round"]) for e in searches] == \
        [("single_agent", n) for n in (1, 1, 2, 2, 3, 3, 4, 4)]
    assert [c["text_format"] for c in calls] == [PlanOutput] + [ReadOutput] * 4 + [VerdictOutput]
    assert r.label == "Refuted" and r.decided_by == "llm" and r.rule is None
    assert len(r.evidence) == 4 and all(e.found_by == "single_agent" for e in r.evidence)
    assert r.key_evidence_ids and r.key_evidence_ids[0] in {e.evidence_id for e in r.evidence}
    assert {e["agent"] for e in events(tracer, "llm_call")} == {"single_agent"}  # no Reader/judges


def test_every_llm_call_is_counted_including_the_verdict(fake):
    fake(read=[reads()], final=[verdict()], tokens=(100, 20))
    parent = llm.TokenMeter()
    meter = llm.TokenMeter(parent=parent)
    r = run_single_agent(CLAIM, ctx(), meter=meter)
    assert (r.llm_calls, r.tokens) == (6, 6 * 120)  # plan + 4 reads + verdict
    assert meter.total == parent.total == 720


def test_models_and_effort_per_step(fake, monkeypatch):
    monkeypatch.setenv("MODEL_SUPPORTER", "m-debater")
    monkeypatch.setenv("MODEL_SUB_JUDGE", "m-judge")
    calls = fake(read=[reads(enough=True)], final=[verdict()])
    run_single_agent(CLAIM, ctx())
    by_step = {c["text_format"]: (c["model"], c["reasoning"]["effort"]) for c in calls}
    assert by_step[PlanOutput] == ("m-debater", "low")
    assert by_step[ReadOutput] == ("m-debater", "low")
    assert by_step[VerdictOutput] == ("m-judge", "medium")


def test_model_override_applies_to_every_step(fake):
    calls = fake(read=[reads(enough=True)], final=[verdict()])
    run_single_agent(CLAIM, ctx(), model="one-model")
    assert {c["model"] for c in calls} == {"one-model"}


def test_enough_stops_early(fake):
    fake(read=[reads(enough=True)], final=[verdict()])
    r = run_single_agent(CLAIM, ctx())
    assert (r.stop_reason, r.rounds_completed, r.searches) == ("enough", 1, 2)


def test_search_budget_of_three_ends_after_two_rounds(fake):
    """What a majority-vote voter with 3 searches gets: 2 + 1, then out of searches."""
    fake(read=[reads()], final=[verdict()])
    r = run_single_agent(CLAIM, ctx(), max_searches=3)
    assert (r.searches, r.rounds_completed, r.stop_reason) == (3, 2, "out_of_searches")


def test_repeated_queries_are_dropped(fake):
    fake(plan=[PlanOutput(queries=[Q("q1"), Q("Q1  "), Q("q2")])],
         read=[reads(chain=False)], final=[verdict()])
    r = run_single_agent(CLAIM, ctx())
    assert r.searches == 2 and r.stop_reason == "no_queries"  # round 2 had nothing new


def test_prompts_list_only_the_allowed_tools(fake):
    calls = fake(read=[reads(enough=True)], final=[verdict()])
    run_single_agent(CLAIM, ctx(budgets=budgets(tools=["web_search"])))
    for c in calls[:2]:  # plan and read
        assert "web_search" in c["instructions"] and "wikipedia" not in c["instructions"]
    calls = fake(read=[reads(enough=True)], final=[verdict()])  # default: all three tools
    run_single_agent(CLAIM, ctx())
    assert "wikipedia_search" in calls[0]["instructions"]


def test_other_search_tools_are_rerouted_to_web_search(fake, tmp_path):
    fake(plan=[PlanOutput(queries=[Q("q1", "wikipedia_search")])],
         read=[reads(enough=True, chain=False)], final=[verdict()])
    tracer = Tracer(tmp_path / "t.jsonl")
    r = run_single_agent(CLAIM, ctx(tracer, budgets=budgets(tools=["web_search"])))
    assert r.searches == 1 and len(r.evidence) == 1
    assert [e["data"]["to"] for e in events(tracer, "rerouted")] == ["web_search"]


# ------------------------------------------------------------------ quote check


def test_only_word_for_word_quotes_are_kept(fake, tmp_path):
    def step(kw):
        real = first_line_of_source_1(kw)
        return ReadOutput(quotes=[
            ReaderQuote(source_id=1, quote=real, stance="supports", note="ok"),
            ReaderQuote(source_id=1, quote="A paraphrase of the page.", stance="supports",
                        note="made up"),
            ReaderQuote(source_id=9, quote=real, stance="supports", note="bad id"),
            ReaderQuote(source_id=1, quote="  ", stance="context", note="empty")],
            enough=True, next_queries=[])
    fake(read=[step], final=[verdict()])
    tracer = Tracer(tmp_path / "t.jsonl")
    r = run_single_agent(CLAIM, ctx(tracer))
    assert len(r.evidence) == 1 and r.evidence[0].quote.startswith("Evidence for q1")
    (ev,) = events(tracer, "evidence_read")
    assert ev["data"]["n_quotes"] == 4 and ev["data"]["n_kept"] == 1
    assert sorted(x["reason"] for x in ev["data"]["rejected"]) == \
        ["bad_source_id", "bad_source_id", "not_verbatim"]


def test_curly_quotes_and_spacing_still_match(fake):
    def step(kw):
        return ReadOutput(quotes=[ReaderQuote(
            source_id=1, quote="EVIDENCE  FOR q1.", stance="supports", note="n")],
            enough=True, next_queries=[])
    fake(read=[step], final=[verdict()])
    assert len(run_single_agent(CLAIM, ctx()).evidence) == 1  # case and whitespace are ignored


# ------------------------------------------------------------------ rules and recovery


def test_no_evidence_gives_not_enough_evidence_without_a_verdict_call(fake):
    calls = fake(read=[ReadOutput(quotes=[], enough=False, next_queries=[])],
                 empty={"q1", "q2"})
    r = run_single_agent(CLAIM, ctx())
    assert (r.label, r.decided_by, r.rule, r.confidence) == \
        ("Not Enough Evidence", "rule", "no_evidence", 100)
    assert VerdictOutput not in [c["text_format"] for c in calls]


def test_label_without_valid_evidence_becomes_not_enough_evidence(fake, tmp_path):
    fake(read=[reads(enough=True)], final=[verdict(label="Supported", key=False)])
    tracer = Tracer(tmp_path / "t.jsonl")
    r = run_single_agent(CLAIM, ctx(tracer))
    assert (r.label, r.decided_by, r.rule) == \
        ("Not Enough Evidence", "rule", "label_without_evidence")
    assert len(events(tracer, "label_without_evidence")) == 1


def test_not_enough_evidence_needs_no_key_evidence(fake):
    fake(read=[reads(enough=True)], final=[verdict(label="Not Enough Evidence", key=False)])
    r = run_single_agent(CLAIM, ctx())
    assert (r.label, r.decided_by, r.rule) == ("Not Enough Evidence", "llm", None)


def test_unknown_evidence_ids_are_dropped_and_confidence_clamped(fake):
    def step(kw):
        ids = re.findall(r'<evidence id="(ev_[0-9a-f]+)"', kw["input"])
        return VerdictOutput(reasoning="r", label="Refuted", confidence=250,
                             key_evidence_ids=["ev_000000", ids[0], ids[0]])
    fake(read=[reads(enough=True)], final=[step])
    r = run_single_agent(CLAIM, ctx())
    assert r.key_evidence_ids == [r.evidence[0].evidence_id] and r.confidence == 100


def test_failed_search_is_skipped_and_logged(fake, tmp_path, monkeypatch):
    fake(read=[reads(enough=True, chain=False)], final=[verdict()])

    def flaky(query, c, n):
        if query == "q1":
            raise RuntimeError("boom")
        return [SearchResult(url="https://ok.example.com", content="Fine page.",
                             source_tool="web_search", backend="fake", query=query)]
    monkeypatch.setitem(guard.BACKENDS, "web_search", flaky)
    tracer = Tracer(tmp_path / "t.jsonl")
    r = run_single_agent(CLAIM, ctx(tracer))
    assert r.searches == 2 and len(r.evidence) == 1 and r.error is None
    assert [e["data"]["query"] for e in events(tracer, "search_skipped")] == ["q1"]


def test_plan_failure_degrades_to_not_enough_evidence(fake, tmp_path):
    fake(plan=[RuntimeError("model down")])
    tracer = Tracer(tmp_path / "t.jsonl")
    r = run_single_agent(CLAIM, ctx(tracer))
    assert (r.stop_reason, r.label, r.searches) == ("error", "Not Enough Evidence", 0)
    assert "model down" in r.error and events(tracer, "single_agent_failed")


def test_read_failure_still_judges_what_was_found(fake):
    fake(read=[reads(), RuntimeError("bad json")], final=[verdict()])
    r = run_single_agent(CLAIM, ctx())
    assert r.stop_reason == "error" and r.rounds_completed == 2
    assert len(r.evidence) == 1 and r.label == "Refuted" and "bad json" in r.error


def test_verdict_failure_becomes_a_rule_verdict(fake):
    fake(read=[reads(enough=True)], final=[RuntimeError("refused")])
    r = run_single_agent(CLAIM, ctx())
    assert (r.label, r.decided_by, r.rule) == ("Not Enough Evidence", "rule", "verdict_failed")
    assert "verdict:" in r.error and "refused" in r.error


# ------------------------------------------------------------------ soft limits


def test_token_budget_is_checked_after_a_round_and_stops_early(fake):
    # plan + read = 2 x 1200 tokens > 1000 after round 1; the verdict still runs and counts
    fake(read=[reads()], final=[verdict()], tokens=(600, 600))
    r = run_single_agent(CLAIM, ctx(budgets=budgets(tokens=1000)))
    assert (r.stop_reason, r.rounds_completed, r.searches) == ("token_budget", 1, 2)
    assert r.llm_calls == 3 and r.tokens == 3 * 1200 and r.label == "Refuted"


def test_time_budget_stops_early(fake):
    fake(read=[reads()], final=[verdict()])
    r = run_single_agent(CLAIM, ctx(), started=time.perf_counter() - 1000)
    assert (r.stop_reason, r.rounds_completed) == ("time_budget", 1)


def test_last_round_is_never_cut_by_the_soft_limit(fake):
    fake(read=[reads()], final=[verdict()], tokens=(600, 600))
    r = run_single_agent(CLAIM, ctx(budgets=budgets(tokens=1000)), max_rounds=1)
    assert (r.stop_reason, r.rounds_completed) == ("max_rounds", 1)


def test_no_gold_or_unknown_fields_in_the_prompts(fake):
    calls = fake(read=[reads(enough=True)], final=[verdict()])
    run_single_agent(CLAIM, ctx())
    for c in calls:
        text = c["instructions"] + c["input"]
        assert CLAIM.text in c["input"] and "gold" not in text.lower()
