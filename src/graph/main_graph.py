"""Main graph: one run per post.

    media         Media Agent: image text + description, audio transcript (no media: no
        |         call; no text and nothing readable -> END, status "not_checked")
    find_claims --no claims--------------------------------------------+
        | Send, one branch per claim (parallel)                        |
    check_claim   (claim subgraph: debate -> sub-judge; a failed       |
        |          branch becomes a Not Enough Evidence rule verdict)  |
    main_judge    final label per claim, cross-claim links             |
        |                                                              |
    report  <----------------------------------------------------------+
        |         overall label by code rule; Writer LLM for the text
    citation_check  (code)
        |
    gate ---------> deliver            citations pass + confident
        |
    human_review    interrupt(): approve -> deliver, edit labels -> report again,
                    reject -> END

    graph = build_graph()                                   # in-memory checkpointer
    cfg = {"configurable": {"thread_id": post.post_id}}
    out = graph.invoke({"post": post}, cfg, context=RunContext(run_id=..., tracer=...))
    if "__interrupt__" in out:                              # waiting for a reviewer
        out = graph.invoke(Command(resume={"action": "approve"}), cfg, context=same_context)
"""

from __future__ import annotations

import re
import time
from operator import add
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, Send, interrupt
from pydantic import BaseModel

from src import llm, schemas
from src.agents.citation_check import check_citations
from src.agents.claim_finder import find_claims
from src.agents.main_judge import main_judge
from src.agents.media import media_context, nothing_readable, read_media
from src.agents.report import write_report
from src.agents.sub_judge import sub_judge
from src.graph.claim_graph import build_claim_graph
from src.graph.context import RunContext, traced
from src.schemas import (
    CitationCheckResult,
    Claim,
    ClaimResult,
    DebateResult,
    GateDecision,
    HumanReview,
    MainJudgeVerdict,
    MediaNote,
    Post,
    Report,
)
from src.tools import guard


class PostState(TypedDict, total=False):
    post: Post
    # Eval only: a post stitched together from several AVeriTeC claims lists (text, dev index)
    # so each extracted claim searches the right knowledge store.
    ks_sources: list[tuple[str, int]]
    media_notes: list[MediaNote]  # one per post.media item, same order
    claims: list[Claim]
    ks_by_claim: dict[str, int]
    claim_results: Annotated[list[ClaimResult], add]  # one per claim branch
    verdict: MainJudgeVerdict
    report: Report
    citations: CitationCheckResult
    gate: GateDecision
    review: HumanReview
    status: str  # "delivered" | "delivered_after_review" | "rejected" | "not_checked"
    # only inside a Send payload:
    claim: Claim
    ks_claim_id: int | None


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def assign_ks(claims: list[Claim], post: Post,
              sources: list[tuple[str, int]] | None) -> dict[str, int]:
    """Which knowledge-store file each claim searches (LOCAL_SEARCH only)."""
    if post.ks_claim_id is not None:
        return {c.claim_id: post.ks_claim_id for c in claims}
    out = {}
    for c in claims:
        if sources:
            words = _words(f"{c.text} {c.original_span}")
            out[c.claim_id] = max(sources, key=lambda s: len(words & _words(s[0])))[1]
    return out


def all_evidence(state: PostState) -> list:
    return [e for r in sorted_results(state) for e in r.debate.evidence]


def sorted_results(state: PostState) -> list[ClaimResult]:
    return sorted(state.get("claim_results", []), key=lambda r: r.claim.rank)


# ---------------------------------------------------------------------------- nodes


@traced("media")
def media_node(state: PostState, runtime: Runtime[RunContext]) -> dict:
    rc, post = runtime.context, state["post"]
    if not post.media:
        return {"media_notes": []}  # text-only post: no call, no cost
    with llm.scope(meter=rc.meter):
        notes = read_media(post, tracer=rc.tracer, run_id=rc.run_id, model=rc.model,
                           limits=rc.budgets.media)
    if nothing_readable(post, notes):
        rc.emit("media_unreadable", agent="media", status="error", n_items=len(notes))
        return {"media_notes": notes, "status": "not_checked"}
    return {"media_notes": notes}


def route_media(state: PostState):
    return END if state.get("status") == "not_checked" else "find_claims"


def _whole_post_text(post: Post, notes: list[MediaNote]) -> str:
    """The fallback claim's text: the post, or what was read from its media."""
    if post.text.strip():
        return post.text
    parts = [t for n in notes if n.ok for t in (n.visible_text, n.transcript) if t.strip()]
    return "\n".join(parts) or post.text


@traced("find_claims")
def find_claims_node(state: PostState, runtime: Runtime[RunContext]) -> dict:
    rc, post = runtime.context, state["post"]
    notes = state.get("media_notes") or []
    try:
        with llm.scope(meter=rc.meter):
            claims = find_claims(post, max_claims=rc.budgets.post.max_claims,
                                 tracer=rc.tracer, run_id=rc.run_id, model=rc.model,
                                 media_block=media_context(notes))
    except Exception as exc:  # recovery: check the whole post as one claim
        rc.emit("claim_finder_failed", agent="claim_finder", status="error",
                error=repr(exc)[:300])
        text = _whole_post_text(post, notes)
        claims = [Claim(post_id=post.post_id, text=text, original_span=text,
                        claim_date=post.claim_date, rank=0)]
    return {"claims": claims, "ks_by_claim": assign_ks(claims, post, state.get("ks_sources"))}


def route_claims(state: PostState):
    if not state["claims"]:
        return "report"  # nothing checkable: the report says "Opinion"
    ks = state.get("ks_by_claim", {})
    return [Send("check_claim", {"claim": c, "ks_claim_id": ks.get(c.claim_id)})
            for c in state["claims"]]


def make_check_claim(claim_graph):
    @traced("check_claim")
    def check_claim(state: PostState, runtime: Runtime[RunContext]) -> dict:
        rc, claim = runtime.context, state["claim"]
        run = rc.claim_run(claim, state.get("ks_claim_id"))
        error = None
        try:
            out = claim_graph.invoke(
                {"claim": claim, "ks_claim_id": state.get("ks_claim_id")}, context=rc)
            debate, verdict = out["debate"], out["sub_verdict"]
        except Exception as exc:  # recovery: this claim becomes Not Enough Evidence
            error = repr(exc)[:300]
            rc.emit("claim_failed", agent="check_claim", status="error",
                    claim_id=claim.claim_id, error=error)
            debate = DebateResult(claim_id=claim.claim_id, claim_text=claim.text, turns=[],
                                  evidence=[], stop_reason="error", rounds_completed=0)
            verdict = sub_judge(debate, tracer=rc.tracer, run_id=rc.run_id)  # rule, no LLM
        return {"claim_results": [ClaimResult(
            claim=claim, debate=debate, sub_verdict=verdict, tokens=run.meter.total,
            seconds=round(time.perf_counter() - run.started, 1), error=error)]}
    return check_claim


@traced("main_judge")
def main_judge_node(state: PostState, runtime: Runtime[RunContext]) -> dict:
    rc, post = runtime.context, state["post"]
    date = post.claim_date.isoformat() if post.claim_date else "unknown"
    with llm.scope(meter=rc.meter):
        return {"verdict": main_judge(sorted_results(state), post_id=post.post_id,
                                      post_date=date, tracer=rc.tracer, run_id=rc.run_id,
                                      model=rc.model)}


@traced("report")
def report_node(state: PostState, runtime: Runtime[RunContext]) -> dict:
    rc = runtime.context
    verdict = state.get("verdict") or MainJudgeVerdict(
        post_id=state["post"].post_id, cross_claim=[], claims=[])
    with llm.scope(meter=rc.meter):
        report = write_report(verdict, all_evidence(state), tracer=rc.tracer,
                              run_id=rc.run_id, model=rc.model)
    return {"verdict": verdict, "report": report}


@traced("citation_check")
def citation_check_node(state: PostState, runtime: Runtime[RunContext]) -> dict:
    rc, post = runtime.context, state["post"]
    ctx = guard.ToolContext(run_id=rc.run_id, claim_id=post.post_id, role="page_fetcher",
                            tracer=rc.tracer, budgets=rc.budgets)
    return {"citations": check_citations(
        state["report"], all_evidence(state), refetch=rc.budgets.gate.refetch_quotes,
        ctx=ctx, tracer=rc.tracer, run_id=rc.run_id)}


def gate_reasons(state: PostState, rc: RunContext) -> list[str]:
    """Why this post needs a human. Empty = deliver."""
    settings, reasons = rc.budgets.gate, []
    if not state["citations"].passed:
        problems = sorted({i.problem for i in state["citations"].issues if i.blocking})
        reasons.append(f"citation check failed: {', '.join(problems)}")
    for n, c in enumerate(state["verdict"].claims, start=1):
        if c.confidence < settings.min_confidence:
            reasons.append(f"claim {n}: low confidence ({c.confidence})")
        if c.overrode_sub_judge and settings.review_on_override:
            reasons.append(f"claim {n}: Main Judge changed the sub-judge's label "
                           f"({c.sub_judge_label} -> {c.label})")
    for n, r in enumerate(sorted_results(state), start=1):
        if r.error:
            reasons.append(f"claim {n}: its branch failed ({r.debate.stop_reason})")
    return reasons


@traced("gate")
def gate_node(state: PostState, runtime: Runtime[RunContext]) -> dict:
    rc = runtime.context
    reviewed = state.get("review") is not None  # a reviewer already signed off
    reasons = [] if reviewed else gate_reasons(state, rc)
    rc.emit("gate", agent="gate", deliver=not reasons, reasons=reasons, reviewed=reviewed)
    return {"gate": GateDecision(deliver=not reasons, reasons=reasons)}


@traced("human_review")
def human_review_node(state: PostState, runtime: Runtime[RunContext]) -> Command:
    rc, report, verdict = runtime.context, state["report"], state["verdict"]
    # interrupt() pauses the run here; the node starts over when a reviewer resumes it.
    answer = interrupt({
        "reasons": state["gate"].reasons,
        "post": state["post"].text,
        "overall_label": report.overall_label,
        "plain_answer": report.plain_answer,
        "claims": [{"claim_id": c.claim_id, "claim": c.claim_text, "label": c.label,
                    "confidence": c.confidence, "reasoning": c.reasoning}
                   for c in verdict.claims],
        "how_to_resume": {"action": "approve | edit | reject",
                          "labels": {"<claim_id>": "<label>"}, "note": ""},
    })
    review = HumanReview.model_validate(answer)
    known = {c.claim_id for c in verdict.claims}
    changes = {k: v for k, v in review.labels.items() if k in known}
    rc.emit("resume", agent="human_review", action=review.action, reviewer=review.reviewer,
            changed=changes, note=review.note)
    if review.action == "reject":
        return Command(goto=END, update={"review": review, "status": "rejected"})
    if review.action == "edit" and changes:
        claims = [c.model_copy(update={
            "label": changes[c.claim_id], "confidence": 100, "decided_by": "human",
            "overrode_sub_judge": changes[c.claim_id] != c.sub_judge_label,
            "reasoning": f"Set by a human reviewer. {review.note}".strip()})
            if c.claim_id in changes and changes[c.claim_id] != c.label else c
            for c in verdict.claims]
        return Command(goto="report", update={  # rewrite the text for the new labels
            "review": review, "verdict": verdict.model_copy(update={"claims": claims})})
    return Command(goto="deliver", update={"review": review})


@traced("deliver")
def deliver_node(state: PostState, runtime: Runtime[RunContext]) -> dict:
    rc = runtime.context
    status = "delivered_after_review" if state.get("review") else "delivered"
    results = sorted_results(state)
    rc.emit("post_summary", agent="graph", status_final=status,
            overall_label=state["report"].overall_label,
            labels=[c.label for c in state["verdict"].claims],
            stop_reasons=[r.debate.stop_reason for r in results],
            n_claims=len(results), n_evidence=sum(len(r.debate.evidence) for r in results),
            tokens=rc.meter.total, input_tokens=rc.meter.input_tokens,
            output_tokens=rc.meter.output_tokens, llm_calls=rc.meter.calls,
            tokens_per_claim=[r.tokens for r in results],
            seconds=round(time.perf_counter() - rc.started, 1))
    return {"status": status}


def build_graph(checkpointer=None):
    """Compile the main graph. interrupt() needs a checkpointer; the default keeps
    checkpoints in memory (a durable one comes later)."""
    g = StateGraph(PostState, context_schema=RunContext)
    g.add_node("media", media_node)
    g.add_node("find_claims", find_claims_node)
    g.add_node("check_claim", make_check_claim(build_claim_graph()))
    g.add_node("main_judge", main_judge_node)
    g.add_node("report", report_node)
    g.add_node("citation_check", citation_check_node)
    g.add_node("gate", gate_node)
    g.add_node("human_review", human_review_node, destinations=("report", "deliver", END))
    g.add_node("deliver", deliver_node)

    g.add_edge(START, "media")
    g.add_conditional_edges("media", route_media, ["find_claims", END])
    g.add_conditional_edges("find_claims", route_claims, ["check_claim", "report"])
    g.add_edge("check_claim", "main_judge")
    g.add_edge("main_judge", "report")
    g.add_edge("report", "citation_check")
    g.add_edge("citation_check", "gate")
    g.add_conditional_edges("gate", lambda s: "deliver" if s["gate"].deliver else "human_review",
                            ["deliver", "human_review"])
    g.add_edge("deliver", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver(serde=state_serde()))


def state_serde() -> JsonPlusSerializer:
    """Checkpoints hold our Pydantic records; tell the serializer they are safe to load."""
    models = [name for name, obj in vars(schemas).items()
              if isinstance(obj, type) and issubclass(obj, BaseModel) and obj is not BaseModel]
    return JsonPlusSerializer(allowed_msgpack_modules=[("src.schemas", n) for n in models])
