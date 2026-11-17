"""Claim subgraph: one claim's debate + sub-judge (the main graph runs one per claim).

    start_round --Send x2--> turn (supporter | skeptic, in parallel)
                             after_plan: a side conceded?  -> finish ("concede")
                --Send x2--> search (each side's queries -> guard -> Evidence Reader)
                             after_search: no evidence     -> finish ("no_evidence")
                                           budget used up  -> finish ("token_budget" | ...)
                                           rounds left     -> start_round
                --Send x2--> closing_turn (no searches)    -> finish ("max_rounds")
    finish -> sub_judge -> END

Same rules as the plain loop in `src/agents/debate.py` (both sides plan from the same
evidence, then both search), but the two sides run at the same time. Nodes are thin: they
call the agent functions and return state updates. A failed turn or search is logged and the
debate goes on with what it has.
"""

from __future__ import annotations

from operator import add
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Send

from src import llm
from src.agents.debate import SIDE_ORDER, budget_stop, finish_debate
from src.agents.debater import debater_turn
from src.agents.sub_judge import sub_judge
from src.graph.context import RunContext, traced
from src.schemas import (
    Claim,
    DebateResult,
    DebateTurnRecord,
    EvidenceQuote,
    SubJudgeVerdict,
)
from src.tools.research import search_and_read

PHASE_ORDER = {"opening": 0, "rebuttal": 1, "closing": 2}


class ClaimState(TypedDict, total=False):
    claim: Claim
    ks_claim_id: int | None
    round: int
    turns: Annotated[list[DebateTurnRecord], add]  # both sides write in the same step
    evidence: Annotated[list[EvidenceQuote], add]
    stop_reason: str | None
    rounds_completed: int
    debate: DebateResult
    sub_verdict: SubJudgeVerdict
    side: str  # only inside a Send payload: which debater this branch is


def ordered(turns: list[DebateTurnRecord]) -> list[DebateTurnRecord]:
    """Parallel branches may land in any order: sort by round, phase, side."""
    return sorted(turns, key=lambda t: (t.round, PHASE_ORDER[t.phase], SIDE_ORDER.index(t.side)))


def _max_rounds(rc: RunContext) -> int:
    return rc.budgets.debate.max_rounds


def _fan_out(node: str, state: ClaimState) -> list[Send]:
    return [Send(node, {**state, "side": side}) for side in SIDE_ORDER]


# ---------------------------------------------------------------------------- nodes


@traced("start_round")
def start_round(state: ClaimState, runtime: Runtime[RunContext]) -> dict:
    runtime.context.claim_run(state["claim"], state.get("ks_claim_id"))  # starts the clock
    return {"round": state.get("round", 0) + 1}


def _turn(state: ClaimState, runtime: Runtime[RunContext], closing: bool) -> dict:
    rc, claim, side, round_ = runtime.context, state["claim"], state["side"], state["round"]
    phase = "closing" if closing else ("opening" if round_ == 1 else "rebuttal")
    budget = rc.budgets.debate
    run = rc.claim_run(claim, state.get("ks_claim_id"))
    try:
        with llm.scope(claim_id=claim.claim_id, meter=run.meter):
            record = debater_turn(
                side, claim, round=round_, max_rounds=_max_rounds(rc), phase=phase,
                max_queries=0 if closing else budget.searches_per_agent_per_round,
                evidence=list(state.get("evidence", [])),
                history=ordered(state.get("turns", [])),
                tracer=rc.tracer, run_id=rc.run_id, model=rc.model)
    except Exception as exc:  # recovery: this side sits the turn out
        rc.emit("turn_failed", agent=side, status="error", claim_id=claim.claim_id,
                round=round_, phase=phase, error=repr(exc)[:300])
        record = DebateTurnRecord(side=side, round=round_, phase=phase,
                                  argument="(no argument: this turn failed)")
    return {"turns": [record]}


@traced("turn")
def turn(state: ClaimState, runtime: Runtime[RunContext]) -> dict:
    return _turn(state, runtime, closing=False)


@traced("closing_turn")
def closing_turn(state: ClaimState, runtime: Runtime[RunContext]) -> dict:
    return _turn(state, runtime, closing=True)


@traced("after_plan")
def after_plan(state: ClaimState, runtime: Runtime[RunContext]) -> dict:
    round_ = state["round"]
    if any(t.concede for t in state["turns"] if t.round == round_ and t.phase != "closing"):
        return {"stop_reason": "concede", "rounds_completed": round_ - 1}
    return {}


@traced("search")
def search(state: ClaimState, runtime: Runtime[RunContext]) -> dict:
    rc, claim, side, round_ = runtime.context, state["claim"], state["side"], state["round"]
    mine = next(t for t in state["turns"]
                if t.side == side and t.round == round_ and t.phase != "closing")
    if not mine.queries:
        return {}
    run = rc.claim_run(claim, state.get("ks_claim_id"))
    try:
        with llm.scope(claim_id=claim.claim_id, meter=run.meter):
            found = search_and_read(claim, mine.queries, run.ctx.as_role(side, round_),
                                    rebuts=mine.targets, store=rc.store)
    except Exception as exc:  # recovery: this side found nothing this round
        rc.emit("search_failed", agent=side, status="error", claim_id=claim.claim_id,
                round=round_, error=repr(exc)[:300])
        found = []
    return {"evidence": found}


@traced("after_search")
def after_search(state: ClaimState, runtime: Runtime[RunContext]) -> dict:
    rc, round_ = runtime.context, state["round"]
    if round_ == 1 and not state.get("evidence"):
        return {"stop_reason": "no_evidence", "rounds_completed": 1}
    run = rc.claim_run(state["claim"])
    stop = budget_stop(run.meter, run.started, rc.budgets)
    if stop and round_ < _max_rounds(rc):
        rc.emit("budget_hit", agent="debate", claim_id=state["claim"].claim_id,
                stop_reason=stop, tokens=run.meter.total)
        return {"stop_reason": stop, "rounds_completed": round_}
    return {}


@traced("finish")
def finish(state: ClaimState, runtime: Runtime[RunContext]) -> dict:
    rc = runtime.context
    evidence = list(state.get("evidence", []))
    turns = [t.model_copy(update={"n_evidence_found": sum(
        e.found_by == t.side and e.round == t.round for e in evidence)})
        if t.phase != "closing" else t for t in ordered(state.get("turns", []))]
    stop = state.get("stop_reason") or "max_rounds"
    done = state.get("rounds_completed") if state.get("stop_reason") else _max_rounds(rc)
    return {"debate": finish_debate(state["claim"], turns, evidence, stop, done,
                                    tracer=rc.tracer, run_id=rc.run_id)}


@traced("sub_judge")
def judge(state: ClaimState, runtime: Runtime[RunContext]) -> dict:
    rc, claim = runtime.context, state["claim"]
    date = claim.claim_date.isoformat() if claim.claim_date else "unknown"
    with llm.scope(claim_id=claim.claim_id, meter=rc.claim_run(claim).meter):
        return {"sub_verdict": sub_judge(state["debate"], claim_date=date, tracer=rc.tracer,
                                         run_id=rc.run_id, model=rc.model)}


# ---------------------------------------------------------------------------- routing


def route_after_plan(state: ClaimState):
    return "finish" if state.get("stop_reason") else _fan_out("search", state)


def route_after_search(state: ClaimState, runtime: Runtime[RunContext]):
    if state.get("stop_reason"):
        return "finish"
    if state["round"] < _max_rounds(runtime.context):
        return "start_round"
    return _fan_out("closing_turn", state)


def build_claim_graph():
    g = StateGraph(ClaimState, context_schema=RunContext)
    for name, fn in [("start_round", start_round), ("turn", turn), ("after_plan", after_plan),
                     ("search", search), ("after_search", after_search),
                     ("closing_turn", closing_turn), ("finish", finish), ("sub_judge", judge)]:
        g.add_node(name, fn)
    g.add_edge(START, "start_round")
    g.add_conditional_edges("start_round", lambda s: _fan_out("turn", s), ["turn"])
    g.add_edge("turn", "after_plan")
    g.add_conditional_edges("after_plan", route_after_plan, ["search", "finish"])
    g.add_edge("search", "after_search")
    g.add_conditional_edges("after_search", route_after_search,
                            ["start_round", "closing_turn", "finish"])
    g.add_edge("closing_turn", "finish")
    g.add_edge("finish", "sub_judge")
    g.add_edge("sub_judge", END)
    return g.compile()
