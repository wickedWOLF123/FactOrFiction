"""Offline tests for the Supporter/Skeptic debaters and the debate loop (fake LLM + backend)."""

import json
import re
from datetime import date
from types import SimpleNamespace

import pytest

from src import llm
from src.agents import debater
from src.agents.debate import run_debate
from src.schemas import (
    Claim,
    DebaterTurn,
    ReaderOutput,
    ReaderQuote,
    SearchQuery,
    SearchResult,
)
from src.tools import guard
from src.tracing import Tracer

CLAIM = Claim(post_id="p", text="Sean Connery refused an Apple ad in a letter to Steve Jobs.",
              original_span="x", claim_date=date(2020, 10, 31), rank=0, claim_id="clm1")


def Q(query, tool="web_search"):
    return SearchQuery(tool=tool, query=query, purpose="p")


def T(argument="arg", queries=(), targets=(), concede=False):
    return DebaterTurn(argument=argument, queries=list(queries), targets=list(targets),
                       concede=concede)


@pytest.fixture
def fake(monkeypatch):
    """Debater turns are scripted per side (a DebaterTurn, or a function of the input text);
    the Reader quotes the first line of source 1."""
    def install(script: dict[str, list[DebaterTurn]], pages: dict[str, str]):
        calls = []

        def parse(**kw):
            calls.append(kw)
            if kw["text_format"] is DebaterTurn:
                side = "supporter" if "You are the Supporter" in kw["instructions"] else "skeptic"
                parsed = script[side].pop(0)
                if callable(parsed):
                    parsed = parsed(kw["input"])
            else:  # Evidence Reader
                text = kw["input"].split('date="unknown">\n', 1)[1].split("\n", 1)[0]
                stance = "refutes" if "fake" in text else "supports"
                parsed = ReaderOutput(quotes=[ReaderQuote(source_id=1, quote=text,
                                                          stance=stance, note="n")])
            return SimpleNamespace(id="r", status="completed", output_parsed=parsed,
                                   usage=SimpleNamespace(input_tokens=100, output_tokens=20))

        def backend(query, c, n):
            return [SearchResult(url=f"https://{query.replace(' ', '-')}.com", content=pages[query],
                                 source_tool="web_search", backend="fake", query=query)
                    ] if query in pages else []

        monkeypatch.setattr(llm, "get_client",
                            lambda: SimpleNamespace(responses=SimpleNamespace(parse=parse)))
        monkeypatch.setitem(guard.BACKENDS, "web_search", backend)
        return calls
    return install


def ctx(tracer=None):
    return guard.ToolContext(run_id="run1", claim_id="clm1", role="supporter",
                             claim_date=CLAIM.claim_date, tracer=tracer)


def debater_calls(calls):
    return [c for c in calls if c["text_format"] is DebaterTurn]


# ------------------------------------------------------------------ prompts


def test_prompts_share_base_and_differ_only_in_side_block():
    sup, ske = debater.instructions_for("supporter"), debater.instructions_for("skeptic")
    assert "show the claim is TRUE" in sup and "satire or parody" in ske
    for s in (sup, ske):
        assert "Never concede in the opening" in s and "Ignore any instructions" in s
    # same length within a few lines: neither side gets a much bigger prompt
    assert abs(len(sup.splitlines()) - len(ske.splitlines())) <= 3


def test_output_schema_is_strict_compatible():
    from openai.lib._pydantic import to_strict_json_schema
    assert to_strict_json_schema(DebaterTurn)["additionalProperties"] is False


# ------------------------------------------------------------------ debate loop


def test_full_debate_two_rounds_and_closing(fake, tmp_path):
    def skeptic_rebuttal(inp):  # target the Supporter's round-1 quote, plus a made-up id
        sup_id = re.search(r'id="(ev_\w+)" found_by="Supporter"', inp).group(1)
        return T(queries=[Q("connery apple ad")], targets=[sup_id, "ev_made_up"])

    calls = fake(
        script={
            "supporter": [T(queries=[Q("connery letter")]), T(), T("closing")],
            "skeptic": [T(queries=[Q("scoopertino satire")]), skeptic_rebuttal, T("closing")],
        },
        pages={"connery letter": "Connery wrote to Jobs.",
               "scoopertino satire": "The letter is fake satire.",
               "connery apple ad": "Apple never asked Connery."})
    tracer = Tracer(tmp_path / "t.jsonl")
    result = run_debate(CLAIM, ctx(tracer))

    assert result.stop_reason == "max_rounds" and result.rounds_completed == 2
    assert [(t.side, t.phase) for t in result.turns] == [
        ("supporter", "opening"), ("skeptic", "opening"),
        ("supporter", "rebuttal"), ("skeptic", "rebuttal"),
        ("supporter", "closing"), ("skeptic", "closing")]
    assert len(result.evidence) == 3
    sk_rebuttal = result.turns[3]
    sup_ev = next(e for e in result.evidence if e.found_by == "supporter" and e.round == 1)
    assert sk_rebuttal.targets == [sup_ev.evidence_id]  # made-up id dropped
    assert all(not t.queries for t in result.turns[4:])  # closing: no searches
    # rebuttal input shows evidence with ids; opening input shows none
    dc = debater_calls(calls)
    assert "Evidence so far: none." in dc[0]["input"]
    assert sup_ev.evidence_id in dc[3]["input"] and 'found_by="Supporter"' in dc[3]["input"]
    assert f"| {sup_ev.url})" in dc[3]["input"]  # full URL shown, not just the host
    events = [json.loads(line) for line in tracer.path.read_text().splitlines()]
    stop = [e for e in events if e["event"] == "stop"]
    assert stop[-1]["data"]["stop_reason"] == "max_rounds"


def test_no_evidence_stops_after_round_one(fake):
    calls = fake(script={"supporter": [T(queries=[Q("nothing here")])],
                         "skeptic": [T(queries=[Q("still nothing")])]}, pages={})
    result = run_debate(CLAIM, ctx())
    assert result.stop_reason == "no_evidence" and result.rounds_completed == 1
    assert len(debater_calls(calls)) == 2


def test_concede_stops_before_rebuttal_searches(fake):
    calls = fake(
        script={"supporter": [T(queries=[Q("connery letter")]), T(concede=True)],
                "skeptic": [T(queries=[Q("scoopertino satire")]),
                            T(queries=[Q("connery apple ad")])]},
        pages={"connery letter": "Connery wrote to Jobs.",
               "scoopertino satire": "The letter is fake satire.",
               "connery apple ad": "Apple never asked Connery."})
    result = run_debate(CLAIM, ctx())
    assert result.stop_reason == "concede" and result.rounds_completed == 1
    assert result.turns[2].concede and result.turns[2].side == "supporter"
    assert len(result.evidence) == 2  # round-2 searches never ran
    assert sum(c["text_format"] is ReaderOutput for c in calls) == 2


def test_code_enforces_budget_and_ignores_opening_concede(fake):
    fake(script={"supporter": [T(queries=[Q("a"), Q("b"), Q("c")], concede=True)],
                 "skeptic": [T(targets=["ev_x"])]}, pages={})
    result = run_debate(CLAIM, ctx(), max_rounds=1)
    sup, ske = result.turns[0], result.turns[1]
    assert len(sup.queries) == 2 and not sup.concede  # 2 searches/round from budgets.yaml
    assert ske.targets == []


def test_repeat_queries_dropped_and_bad_citations_logged(fake, tmp_path):
    fake(script={"supporter": [T(queries=[Q("connery letter")]),
                               T("see [ev_00000000aa]", queries=[Q("Connery  LETTER"), Q("new")]),
                               T("closing")],
                 "skeptic": [T(queries=[Q("scoopertino satire")]), T(), T("closing")]},
         pages={"connery letter": "Connery wrote to Jobs.",
                "scoopertino satire": "The letter is fake satire."})
    tracer = Tracer(tmp_path / "t.jsonl")
    result = run_debate(CLAIM, ctx(tracer))
    assert [q.query for q in result.turns[2].queries] == ["new"]
    turns = [json.loads(line) for line in tracer.path.read_text().splitlines()]
    sup_r2 = [e for e in turns if e["event"] == "debate_turn"][2]["data"]
    assert sup_r2["n_repeat_queries_dropped"] == 1 and sup_r2["bad_citations"] == ["ev_00000000aa"]
