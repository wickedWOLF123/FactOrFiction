"""Offline tests for the LangGraph graphs (fake LLM + fake search backend)."""

import json
from datetime import date
from types import SimpleNamespace

import pytest
from langgraph.types import Command

from src import llm
from src.graph.context import RunContext
from src.graph.main_graph import assign_ks, build_graph
from src.schemas import (
    Claim,
    ClaimFinderOutput,
    DebaterTurn,
    EvidenceReview,
    ExtractedClaim,
    LabelWeights,
    MainClaimDecision,
    MainJudgeOutput,
    Post,
    ReaderOutput,
    ReaderQuote,
    SearchQuery,
    SearchResult,
    SubJudgeOutput,
    WriterClaimLine,
    WriterOutput,
)
from src.tools import guard
from src.tracing import Tracer

POST = Post(text="Cats are fish. Dogs are mammals.", claim_date=date(2024, 1, 1), post_id="p1")


def decision(n, label="Refuted", confidence=90, refs=("E1",)):
    return MainClaimDecision(claim_number=n, stronger_side="skeptic", reasoning="See [E1].",
                             label=label, confidence=confidence, key_evidence_refs=list(refs))


@pytest.fixture
def world(monkeypatch, tmp_path):
    """A fake model for every agent plus a fake web backend. `cfg` tweaks the behaviour."""
    cfg = SimpleNamespace(
        claims=["Cats are fish.", "Dogs are mammals."], fail_agents=set(), fail_claim=None,
        judge=lambda n: MainJudgeOutput(cross_claim_findings=[],
                                        decisions=[decision(i) for i in range(1, n + 1)]),
        calls=[])

    def parse(**kw):
        fmt, text = kw["text_format"], kw["input"]
        cfg.calls.append(fmt.__name__)
        if fmt.__name__ in cfg.fail_agents:
            raise RuntimeError("model down")
        if fmt is ClaimFinderOutput:
            parsed = ClaimFinderOutput(
                claims=[ExtractedClaim(claim=c, original_span=c) for c in cfg.claims],
                skipped=[])
        elif fmt is DebaterTurn:
            if cfg.fail_claim and cfg.fail_claim in text:
                raise RuntimeError("debater down")
            opening = "round 1 of" in text
            side = "sup" if "You are the Supporter" in kw["instructions"] else "skp"
            claim = text.split("<claim>")[1].split("</claim>")[0]
            parsed = DebaterTurn(
                argument="arg", targets=[], concede=False,
                queries=[SearchQuery(tool="web_search", query=f"{side} {claim}", purpose="p")]
                if opening else [])
        elif fmt is ReaderOutput:
            quote = text.split('date="unknown">\n', 1)[1].split("\n", 1)[0]
            parsed = ReaderOutput(quotes=[ReaderQuote(source_id=1, quote=quote,
                                                      stance="refutes", note="n")])
        elif fmt is SubJudgeOutput:
            ids = [x.split('"')[0] for x in text.split('<evidence id="')[1:]]
            parsed = SubJudgeOutput(
                evidence_review=[EvidenceReview(evidence_id=i, relevance="direct",
                                                stance="refutes", reliability="reliable",
                                                note="n") for i in ids],
                stronger_side="skeptic", reasoning=f"[{ids[0]}]",
                label_weights=LabelWeights(supported=5, refuted=85, not_enough_evidence=5,
                                           conflicting_evidence_cherrypicking=5),
                key_evidence_ids=ids[:1])
        elif fmt is MainJudgeOutput:
            parsed = cfg.judge(text.count("<claim number="))
        elif fmt is WriterOutput:
            n = text.count("<claim number=")
            parsed = WriterOutput(
                why="It is false.", strongest_evidence_ref="E1", links="",
                claim_lines=[WriterClaimLine(claim_number=i, reason="False [E1].",
                                             detail="Checked [E1].")
                             for i in range(1, n + 1)])
        return SimpleNamespace(id="r", status="completed", output_parsed=parsed,
                               usage=SimpleNamespace(input_tokens=100, output_tokens=20))

    def backend(query, c, n):
        return [SearchResult(url=f"https://{query.replace(' ', '-').replace('.', '')}.com",
                             content=f"Page about {query}", source_tool="web_search",
                             backend="fake", query=query)]

    monkeypatch.setattr(llm, "get_client",
                        lambda: SimpleNamespace(responses=SimpleNamespace(parse=parse)))
    monkeypatch.setitem(guard.BACKENDS, "web_search", backend)
    cfg.tracer = Tracer(tmp_path / "t.jsonl")
    cfg.rc = RunContext(run_id="t", tracer=cfg.tracer)
    cfg.graph = build_graph()
    cfg.thread = {"configurable": {"thread_id": "t1"}}
    cfg.run = lambda post=POST, **extra: cfg.graph.invoke({"post": post, **extra}, cfg.thread,
                                                          context=cfg.rc)
    cfg.events = lambda: [json.loads(x) for x in cfg.tracer.path.read_text().splitlines()]
    return cfg


def test_two_claims_run_in_parallel_branches_and_deliver(world):
    out = world.run()
    assert out["status"] == "delivered" and "__interrupt__" not in out
    assert [r.claim.text for r in sorted(out["claim_results"], key=lambda r: r.claim.rank)] \
        == world.claims
    for r in out["claim_results"]:  # each side searched once in round 1, then closed
        assert r.debate.stop_reason == "max_rounds" and len(r.debate.evidence) == 2
        assert [(t.side, t.phase) for t in r.debate.turns] == [
            ("supporter", "opening"), ("skeptic", "opening"),
            ("supporter", "rebuttal"), ("skeptic", "rebuttal"),
            ("supporter", "closing"), ("skeptic", "closing")]
        assert r.debate.turns[0].n_evidence_found == 1 and r.tokens > 0
    assert [c.label for c in out["verdict"].claims] == ["Refuted", "Refuted"]
    assert out["report"].overall_label == "Refuted" and out["citations"].passed
    # the report cites real ids, not E-references
    first = out["claim_results"][0].debate.evidence[0].evidence_id
    assert "E1" not in out["report"].full_report and out["report"].strongest_evidence_id
    assert first.startswith("ev_")
    ev = world.events()
    summary = next(e for e in ev if e["event"] == "post_summary")["data"]
    assert summary["n_claims"] == 2 and summary["llm_calls"] == world.rc.meter.calls
    assert summary["tokens"] == world.rc.meter.total == 120 * len(world.calls)
    # every claim-level LLM call is tagged with its claim id
    tagged = [e for e in ev if e["event"] == "llm_call" and e["agent"] in ("supporter", "skeptic")]
    assert tagged and all(e["data"].get("claim_id") for e in tagged)
    assert {e["agent"] for e in ev if e["event"] == "node_start"} >= {
        "find_claims", "check_claim", "turn", "search", "sub_judge", "main_judge", "report",
        "citation_check", "gate", "deliver"}


def test_no_claims_is_an_opinion_without_debate(world):
    world.claims = []
    out = world.run()
    assert out["report"].overall_label == "Opinion" and out["status"] == "delivered"
    assert world.calls == ["ClaimFinderOutput"]


def test_low_confidence_interrupts_then_approve(world):
    world.judge = lambda n: MainJudgeOutput(
        cross_claim_findings=[], decisions=[decision(1, confidence=30), decision(2)])
    out = world.run()
    assert "status" not in out
    payload = out["__interrupt__"][0].value
    assert payload["reasons"] == ["claim 1: low confidence (30)"]
    out = world.graph.invoke(Command(resume={"action": "approve"}), world.thread,
                             context=world.rc)
    assert out["status"] == "delivered_after_review"
    assert [e["data"]["action"] for e in world.events() if e["event"] == "resume"] == ["approve"]


def test_review_edit_changes_label_and_rewrites_report(world):
    world.judge = lambda n: MainJudgeOutput(
        cross_claim_findings=[], decisions=[decision(1, confidence=30), decision(2)])
    out = world.run()
    cid = out["__interrupt__"][0].value["claims"][1]["claim_id"]
    writer_calls = world.calls.count("WriterOutput")
    out = world.graph.invoke(
        Command(resume={"action": "edit", "labels": {cid: "Supported", "nope": "Refuted"},
                        "note": "Dogs are mammals."}), world.thread, context=world.rc)
    assert out["status"] == "delivered_after_review"
    second = out["verdict"].claims[1]
    assert (second.label, second.decided_by, second.confidence) == ("Supported", "human", 100)
    assert out["report"].claim_rows[1].label == "Supported"
    assert out["report"].overall_label == "Refuted"  # claim 1 is still Refuted
    assert world.calls.count("WriterOutput") == writer_calls + 1


def test_review_reject_ends_without_delivery(world):
    world.judge = lambda n: MainJudgeOutput(
        cross_claim_findings=[], decisions=[decision(1, confidence=30), decision(2)])
    world.run()
    out = world.graph.invoke(Command(resume={"action": "reject"}), world.thread,
                             context=world.rc)
    assert out["status"] == "rejected"
    assert not any(e["event"] == "post_summary" for e in world.events())


def test_override_goes_to_review(world):
    world.judge = lambda n: MainJudgeOutput(
        cross_claim_findings=[], decisions=[decision(1, label="Supported"), decision(2)])
    out = world.run()
    assert "changed the sub-judge's label" in out["__interrupt__"][0].value["reasons"][0]


def test_failed_debater_turns_degrade_to_no_evidence(world):
    world.fail_claim = "Cats are fish."
    out = world.run()
    bad, good = sorted(out["claim_results"], key=lambda r: r.claim.rank)
    assert bad.debate.stop_reason == "no_evidence" and bad.sub_verdict.decided_by == "rule"
    assert good.debate.stop_reason == "max_rounds"
    assert sum(e["event"] == "turn_failed" for e in world.events()) == 2


def test_main_judge_and_writer_failures_fall_back(world):
    world.fail_agents = {"MainJudgeOutput", "WriterOutput"}
    out = world.run()
    assert [c.decided_by for c in out["verdict"].claims] == ["fallback", "fallback"]
    assert [c.label for c in out["verdict"].claims] == ["Refuted", "Refuted"]
    assert out["report"].written_by == "template" and out["citations"].passed
    assert out["status"] == "delivered"


def test_claim_finder_failure_checks_whole_post(world):
    world.fail_agents = {"ClaimFinderOutput"}
    out = world.run()
    assert [c.text for c in out["claims"]] == [POST.text]


def test_token_budget_stops_before_round_two(world):
    tight = world.rc.budgets.model_copy(update={"debate": world.rc.budgets.debate.model_copy(
        update={"max_tokens_per_claim": 400, "max_rounds": 3})})
    world.rc = RunContext(run_id="t", tracer=world.tracer, budgets=tight)
    world.claims = ["Cats are fish."]
    out = world.run()
    debate = out["claim_results"][0].debate
    assert debate.stop_reason == "token_budget" and debate.rounds_completed == 1
    assert [t.phase for t in debate.turns] == ["opening", "opening"]


def test_assign_ks_matches_claims_to_their_source():
    claims = [Claim(post_id="p", text="Dogs are mammals", original_span="x", rank=0),
              Claim(post_id="p", text="Cats are fish", original_span="x", rank=1)]
    got = assign_ks(claims, Post(text="t"), [("Cats are a kind of fish.", 7),
                                             ("All dogs are mammals.", 9)])
    assert list(got.values()) == [9, 7]
    assert set(assign_ks(claims, Post(text="t", ks_claim_id=3), None).values()) == {3}
