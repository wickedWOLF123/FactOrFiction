"""Offline tests for the post-level agents: Main Judge, Report (Writer), Citation Check."""

import json
from types import SimpleNamespace

import pytest

from src import llm
from src.agents import citation_check as cc
from src.agents import main_judge as mj
from src.agents import report as rp
from src.agents.refs import EvidenceRefs
from src.schemas import (
    LABELS,
    Claim,
    ClaimResult,
    CrossClaimFinding,
    DebateResult,
    EvidenceQuote,
    FinalClaimVerdict,
    MainClaimDecision,
    MainJudgeOutput,
    MainJudgeVerdict,
    SubJudgeVerdict,
    WriterClaimLine,
    WriterOutput,
)
from src.tools import guard
from src.tracing import Tracer

CONFLICTING = "Conflicting Evidence/Cherrypicking"


def EV(eid, claim_id, quote="q", verbatim=True):
    return EvidenceQuote(evidence_id=eid, claim_id=claim_id, claim_text="c", quote=quote,
                         url=f"https://www.{eid.replace('_', '')}.com/x", stance="refutes",
                         note="n", found_by="skeptic", round=1, source_tool="web_search",
                         backend="fake", query="q", verbatim=verbatim)


def RESULT(n, evidence_ids, top="Refuted", weight=80):
    cid = f"clm{n}"
    evidence = [EV(i, cid) for i in evidence_ids]
    weights = {k: 0 for k in LABELS} | {top: weight, "Not Enough Evidence": 100 - weight}
    return ClaimResult(
        claim=Claim(claim_id=cid, post_id="p", text=f"claim {n}", original_span="x", rank=n - 1),
        debate=DebateResult(claim_id=cid, claim_text=f"claim {n}", turns=[], evidence=evidence,
                            stop_reason="max_rounds" if evidence else "no_evidence",
                            rounds_completed=2),
        sub_verdict=SubJudgeVerdict(
            claim_id=cid, claim_text=f"claim {n}", evidence_review=[],
            stronger_side="skeptic", reasoning=f"Because [{evidence_ids[0]}]." if evidence
            else "No evidence.", weights=weights, top_label=top,
            key_evidence_ids=evidence_ids[:1], side_label_mismatch=False,
            decided_by="llm" if evidence else "rule",
            stop_reason="max_rounds" if evidence else "no_evidence"))


RESULTS = [RESULT(1, ["ev_aaaaaaaaaa", "ev_bbbbbbbbbb"]), RESULT(2, ["ev_cccccccccc"])]
EVIDENCE = [e for r in RESULTS for e in r.debate.evidence]


def D(n, label="Refuted", refs=("E1",), confidence=90, reasoning="See [E1]."):
    return MainClaimDecision(claim_number=n, stronger_side="skeptic", reasoning=reasoning,
                             label=label, confidence=confidence, key_evidence_refs=list(refs))


@pytest.fixture
def fake(monkeypatch):
    def install(out):
        calls = []

        def parse(**kw):
            calls.append(kw)
            if isinstance(out, Exception):
                raise out
            return SimpleNamespace(id="r", status="completed", output_parsed=out,
                                   usage=SimpleNamespace(input_tokens=100, output_tokens=20))

        monkeypatch.setattr(llm, "get_client",
                            lambda: SimpleNamespace(responses=SimpleNamespace(parse=parse)))
        return calls
    return install


def events(tracer, name):
    return [json.loads(x)["data"] for x in tracer.path.read_text().splitlines()
            if json.loads(x)["event"] == name]


# ------------------------------------------------------------------------------ refs


def test_refs_round_trip_and_unknown_refs():
    refs = EvidenceRefs(EVIDENCE)
    assert refs.with_refs("see [ev_bbbbbbbbbb]") == "see [E2]"
    assert refs.with_ids("[E2] and [E9], E3") == (
        "[ev_bbbbbbbbbb] and [E9], ev_cccccccccc", ["E9"])
    assert refs.resolve(["E1", "[E3]", "E1", "E7", "ev_bbbbbbbbbb", ""]) == (
        ["ev_aaaaaaaaaa", "ev_cccccccccc", "ev_bbbbbbbbbb"], ["E7"])


# ------------------------------------------------------------------------------ Main Judge


def test_main_judge_schema_is_strict_compatible():
    for model in (MainJudgeOutput, WriterOutput):
        schema = model.model_json_schema()
        for d in [schema, *schema.get("$defs", {}).values()]:
            assert set(d.get("required", [])) == set(d["properties"])


def test_main_judge_input_shows_all_claims_with_refs_not_ids():
    text = mj.build_input(RESULTS, EvidenceRefs(EVIDENCE), "2024-01-01")
    assert '<claim number="2">' in text and 'ref="E3" claim="2"' in text
    assert "ev_" not in text and "Reasoning: Because [E1]." in text


def test_main_judge_maps_refs_and_flags_override(fake, tmp_path):
    fake(MainJudgeOutput(
        cross_claim_findings=[
            CrossClaimFinding(kind="shared_evidence", claim_numbers=[1, 2],
                              evidence_refs=["E3", "E8"], note="[E3] also bears on claim 1."),
            CrossClaimFinding(kind="other", claim_numbers=[2], evidence_refs=[], note="solo")],
        decisions=[D(1, label="Supported", refs=("E3", "E99"), reasoning="[E3] shows it."),
                   D(2), D(2, label="Supported"), D(7)]))
    tracer = Tracer(tmp_path / "t.jsonl")
    v = mj.main_judge(RESULTS, post_id="p", tracer=tracer)
    one, two = v.claims
    assert (one.label, one.overrode_sub_judge, one.decided_by) == ("Supported", True, "llm")
    assert one.key_evidence_ids == ["ev_cccccccccc"]  # a quote found for claim 2
    assert one.reasoning == "[ev_cccccccccc] shows it."
    assert (two.label, two.overrode_sub_judge) == ("Refuted", False)  # first decision wins
    assert [(x.kind, x.claim_ids, x.evidence_ids) for x in v.cross_claim] == [
        ("shared_evidence", ["clm1", "clm2"], ["ev_cccccccccc"])]
    data = events(tracer, "main_judge")[0]
    assert data["bad_refs"] == ["E8", "E99"] and data["overrides"] == ["clm1"]
    assert data["n_findings_dropped"] == 1


def test_main_judge_falls_back_per_claim(fake):
    # claim 1: a label with no real evidence behind it; claim 2: no decision at all
    fake(MainJudgeOutput(cross_claim_findings=[],
                         decisions=[D(1, label="Supported", refs=("E42",))]))
    v = mj.main_judge(RESULTS, post_id="p")
    assert [(c.label, c.decided_by, c.confidence) for c in v.claims] == [
        ("Refuted", "fallback", 80), ("Refuted", "fallback", 80)]


def test_main_judge_clamps_confidence_and_allows_nee_without_evidence(fake):
    fake(MainJudgeOutput(cross_claim_findings=[], decisions=[
        D(1, confidence=250), D(2, label="Not Enough Evidence", refs=(), confidence=-5)]))
    v = mj.main_judge(RESULTS, post_id="p")
    assert [(c.label, c.confidence) for c in v.claims] == [
        ("Refuted", 100), ("Not Enough Evidence", 0)]


def test_main_judge_llm_failure_keeps_sub_judge_labels(fake, tmp_path):
    fake(RuntimeError("down"))
    tracer = Tracer(tmp_path / "t.jsonl")
    v = mj.main_judge(RESULTS, post_id="p", tracer=tracer)
    assert [c.decided_by for c in v.claims] == ["fallback", "fallback"]
    assert events(tracer, "main_judge")[0]["note"].startswith("llm_failed")


def test_main_judge_no_evidence_is_a_rule_without_llm(fake):
    calls = fake(RuntimeError("must not be called"))
    v = mj.main_judge([RESULT(1, [], top="Not Enough Evidence", weight=100)], post_id="p")
    assert not calls
    assert (v.claims[0].label, v.claims[0].decided_by) == ("Not Enough Evidence", "rule")


# ------------------------------------------------------------------------------ Report


@pytest.mark.parametrize("labels, want", [
    ([], "Opinion"),
    (["Supported", "Refuted"], "Refuted"),
    ([CONFLICTING, "Refuted"], "Refuted"),
    (["Supported", "Supported"], "Supported"),
    (["Supported", CONFLICTING], CONFLICTING),
    ([CONFLICTING], CONFLICTING),
    (["Supported", "Not Enough Evidence"], "Not Enough Evidence"),
    ([CONFLICTING, "Not Enough Evidence"], "Not Enough Evidence"),
    (["Not Enough Evidence"], "Not Enough Evidence"),
])
def test_overall_label_rule(labels, want):
    assert rp.overall_label(labels) == want


def V(labels=("Refuted", "Supported"), keys=(("ev_aaaaaaaaaa",), ("ev_cccccccccc",))):
    return MainJudgeVerdict(post_id="p", cross_claim=[], claims=[
        FinalClaimVerdict(claim_id=f"clm{n}", claim_text=f"claim {n}", label=label,
                          confidence=90, stronger_side="skeptic",
                          reasoning=f"Judge says [{key[0]}]." if key else "Nothing found.",
                          key_evidence_ids=list(key), sub_judge_label=label,
                          overrode_sub_judge=False, decided_by="llm")
        for n, (label, key) in enumerate(zip(labels, keys, strict=True), start=1)])


def test_report_labels_come_from_code_and_refs_become_ids(fake, tmp_path):
    calls = fake(WriterOutput(
        why="One part is false [E1].", strongest_evidence_ref="E1",
        claim_lines=[
            WriterClaimLine(claim_number=1, reason="It is false [E1] [E9].",
                            detail="The quote says otherwise [E1]."),
            WriterClaimLine(claim_number=2, reason="It is true.", detail="It holds [E3].")],
        links="ignored: the judge found no links"))
    tracer = Tracer(tmp_path / "t.jsonl")
    r = rp.write_report(V(), EVIDENCE, tracer=tracer)
    assert (r.overall_label, r.headline, r.written_by) == (
        "Refuted", "False or misleading.", "llm")
    assert r.why == "One part is false."
    assert r.strongest_source == "https://www.evaaaaaaaaaa.com/x"
    assert r.plain_answer.count("\n") == 2
    assert r.claim_rows[0].evidence_ids == ["ev_aaaaaaaaaa"]
    assert "[E9]" in r.claim_rows[0].reason  # left for the Citation Check to catch
    assert r.claim_rows[1].evidence_ids == ["ev_cccccccccc"]  # no citation -> judge's ids
    assert r.full_report == (  # label lines come from code, not the Writer
        "Claim 1: claim 1\nVerdict: Refuted.\nThe quote says otherwise [ev_aaaaaaaaaa].\n\n"
        "Claim 2: claim 2\nVerdict: Supported.\nIt holds [ev_cccccccccc].")
    assert events(tracer, "report")[0]["bad_refs"] == ["E9"]
    # the Writer sees only key evidence, as references
    assert "ev_" not in calls[0]["input"] and 'label="Refuted"' in calls[0]["input"]
    assert "E2" not in calls[0]["input"]


def test_report_templates_need_no_llm(fake):
    calls = fake(RuntimeError("must not be called"))
    opinion = rp.write_report(MainJudgeVerdict(post_id="p", cross_claim=[], claims=[]), [])
    assert (opinion.overall_label, opinion.written_by) == ("Opinion", "template")
    assert opinion.plain_answer.count("\n") == 1 and not opinion.claim_rows
    nee = rp.write_report(V(labels=("Not Enough Evidence",), keys=((),)), [])
    assert nee.overall_label == "Not Enough Evidence" and nee.headline == "Couldn't verify."
    assert not calls


def test_report_writer_failure_uses_judge_text(fake):
    fake(RuntimeError("down"))
    r = rp.write_report(V(), EVIDENCE)
    assert r.written_by == "template" and r.overall_label == "Refuted"
    assert r.claim_rows[0].reason == "Judge says [ev_aaaaaaaaaa]."
    assert r.strongest_evidence_id == "ev_aaaaaaaaaa" and "ev_" not in r.why


# ------------------------------------------------------------------------------ Citation Check


def REPORT(**kw):
    fake_report = rp.template_report(V(), "Refuted", {e.evidence_id: e for e in EVIDENCE})
    return fake_report.model_copy(update=kw)


def problems(result):
    return [(i.problem, i.evidence_id, i.blocking) for i in result.issues]


def test_citation_check_passes_clean_report(tmp_path):
    tracer = Tracer(tmp_path / "t.jsonl")
    result = cc.check_citations(REPORT(), EVIDENCE, tracer=tracer)
    assert result.passed and result.n_cited == 2 and not result.issues
    assert events(tracer, "citation_check")[0]["passed"] is True


def test_citation_check_catches_unknown_ids_and_leftover_refs():
    report = REPORT(full_report="See [ev_ffffffffff] and [E9].")
    result = cc.check_citations(report, EVIDENCE)
    assert not result.passed
    assert problems(result) == [("unknown_id", "ev_ffffffffff", True),
                                ("unknown_id", "E9", True)]


def test_citation_check_cross_claim_citation_is_only_a_note():
    report = REPORT()
    rows = [report.claim_rows[0].model_copy(update={"evidence_ids": ["ev_cccccccccc"],
                                                    "reason": "x"}), report.claim_rows[1]]
    result = cc.check_citations(report.model_copy(update={"claim_rows": rows}), EVIDENCE)
    assert result.passed and problems(result) == [("wrong_claim", "ev_cccccccccc", False)]


def test_citation_check_blocks_uncited_verdict_and_non_verbatim_quote():
    report = REPORT()
    rows = [report.claim_rows[0].model_copy(update={"evidence_ids": [], "reason": "x"}),
            report.claim_rows[1]]
    evidence = [EV("ev_aaaaaaaaaa", "clm1"), EV("ev_cccccccccc", "clm2", verbatim=False)]
    result = cc.check_citations(
        report.model_copy(update={"claim_rows": rows, "strongest_evidence_id": None}), evidence)
    assert problems(result) == [("no_citation", "", True),
                                ("not_verbatim", "ev_cccccccccc", True)]


def test_citation_check_refetch(monkeypatch):
    pages = {"https://www.evaaaaaaaaaa.com/x": "<p>totally different</p>"}

    def fetch(url, timeout):
        if url not in pages:
            raise OSError("gone")
        return url, "t", pages[url]

    monkeypatch.setattr(guard.backends, "fetch_page", fetch)
    monkeypatch.setattr(guard.time, "sleep", lambda s: None)
    ctx = guard.ToolContext(run_id="t", claim_id="p", role="page_fetcher")
    result = cc.check_citations(REPORT(), EVIDENCE, refetch=True, ctx=ctx)
    assert result.refetched and not result.passed
    assert problems(result) == [("quote_not_at_url", "ev_aaaaaaaaaa", True),
                                ("url_unreachable", "ev_cccccccccc", False)]
