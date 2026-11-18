"""No-Skeptic ablation of our system: the Supporter works alone, then the same two judges.

    round 1   Supporter plans up to 4 searches -> search_and_read (Evidence Reader)
              stop "no_evidence" if nothing was found
    round 2   Supporter sees the evidence, argues, plans up to 4 more searches
              stop "concede" if it concedes (before spending the searches)
    closing   a closing turn, no searches                          -> stop "max_rounds"
    then      sub_judge -> main_judge (on one ClaimResult), as in the full system

2 rounds x 4 searches = the same 8 searches as the full system (2 sides x 2 rounds x 2). Same
debate rules as the team's (src/agents/debate.py, src/graph/claim_graph.py): a concession
counts only from round 2 (debater.py:190 drops an opening one), and the token / time limit
(`budget_stop`) is checked after round 1 only; a hit goes straight to the judges with no
closing turn (claim_graph.py:140-147 and 183-185, debate.py:75-79). Every LLM call, both
judges included, is counted on the claim's TokenMeter.

The Supporter's prompt is the team's, unchanged: it still mentions a Skeptic (logged once per
run as `prompt_mentions_skeptic`). That is part of what this ablation measures.

Try it on an AVeriTeC claim (searches its knowledge store; costs a few cents):
    uv run python -m src.baselines.no_skeptic 0
"""

from __future__ import annotations

import time

from pydantic import BaseModel, ConfigDict

from src import llm
from src.agents.debate import budget_stop, finish_debate
from src.agents.debater import debater_turn, instructions_for
from src.agents.main_judge import main_judge
from src.agents.sub_judge import sub_judge
from src.baselines.common import fresh_context
from src.schemas import (
    Claim,
    ClaimResult,
    DebateResult,
    DebateTurnRecord,
    EvidenceQuote,
    FinalClaimVerdict,
    SubJudgeVerdict,
    TraceEvent,
)
from src.tools import guard
from src.tools.research import search_and_read

SIDE = "supporter"
ROUNDS = 2
SEARCHES_PER_ROUND = 4  # 2 rounds x 4 = 8 searches


class NoSkepticResult(BaseModel):
    """One run's outcome: the debate, both judges' verdicts and what the claim cost."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str
    debate: DebateResult
    sub_verdict: SubJudgeVerdict
    verdict: FinalClaimVerdict  # the Main Judge's, final
    searches: int
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    seconds: float = 0.0
    error: str | None = None

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens


def run_no_skeptic(
    claim: Claim,
    ctx: guard.ToolContext,
    *,
    rounds: int = ROUNDS,
    per_round: int = SEARCHES_PER_ROUND,
    meter: llm.TokenMeter | None = None,
    started: float | None = None,
    model: str | None = None,
) -> NoSkepticResult:
    """Run the ablation on one claim. Never raises: a failure ends the debate with stop_reason
    "error" and the judges work with what was found (a failed sub-judge -> no evidence, like
    check_claim in the main graph).

    ctx      claim date, claim index, tracer and budgets; the search budget is replaced by one
             of `per_round` searches per round
    meter    the claim's TokenMeter (default: a new one)
    started  time.perf_counter() when the claim's clock began (default: now)
    """
    t0 = time.perf_counter()
    started = t0 if started is None else started
    meter = meter if meter is not None else llm.TokenMeter()
    cctx = fresh_context(ctx, role=SIDE, per_round=per_round)
    turns: list[DebateTurnRecord] = []
    evidence: list[EvidenceQuote] = []
    stop, done, error = "max_rounds", 0, None

    def emit(event: str, status: str = "ok", **data) -> None:
        if cctx.tracer is not None:
            cctx.tracer.emit(TraceEvent(run_id=cctx.run_id, event=event, agent="no_skeptic",
                                        status=status, data={"claim_id": claim.claim_id, **data}))

    def turn(round_: int, phase: str, max_queries: int) -> DebateTurnRecord:
        return debater_turn(SIDE, claim, round=round_, max_rounds=rounds, phase=phase,
                            max_queries=max_queries, evidence=list(evidence),
                            history=list(turns), tracer=cctx.tracer, run_id=cctx.run_id,
                            model=model)

    emit("prompt_mentions_skeptic", mentions_skeptic="Skeptic" in instructions_for(SIDE))
    date = claim.claim_date.isoformat() if claim.claim_date else "unknown"
    with llm.scope(claim_id=claim.claim_id, meter=meter):
        try:
            for round_ in range(1, rounds + 1):
                t = turn(round_, "opening" if round_ == 1 else "rebuttal", per_round)
                turns.append(t)
                # Team: a concession stops the debate before any search (claim_graph.py:111-114,
                # debate.py:65-66). A round-1 one never gets here: debater.py:190 sets
                # concede=False in the opening, so it is ignored and round 1 searches.
                if t.concede:
                    stop = "concede"
                    break
                found = search_and_read(claim, t.queries, cctx.as_role(SIDE, round_),
                                        rebuts=t.targets, store=None)
                t.n_evidence_found = len(found)
                evidence.extend(found)
                done = round_
                if round_ == 1 and not evidence:
                    stop = "no_evidence"
                    break
                # Soft limit after every search round except the last. A hit ends the debate
                # with no closing turn (team: after_search -> finish, claim_graph.py:143-147).
                if round_ < rounds:
                    limit = budget_stop(meter, started, cctx.budgets)
                    if limit:
                        stop = limit
                        emit("budget_hit", stop_reason=stop, tokens=meter.total)
                        break
            else:  # all rounds done: the closing turn, no searches (stop stays "max_rounds")
                turns.append(turn(rounds, "closing", 0))
        except Exception as exc:  # recovery: judge what we have
            stop, error = "error", repr(exc)[:300]
            emit("no_skeptic_failed", status="error", error=error)

        debate = finish_debate(claim, turns, evidence, stop, done, tracer=cctx.tracer,
                               run_id=cctx.run_id)
        claim_error = None
        try:
            sub = sub_judge(debate, claim_date=date, tracer=cctx.tracer, run_id=cctx.run_id,
                            model=model)
        except Exception as exc:  # recovery: like check_claim, no evidence -> rule verdict
            error = f"{error + '; ' if error else ''}sub_judge: {exc!r}"[:300]
            claim_error = error
            emit("sub_judge_failed", status="error", error=error)
            debate = DebateResult(claim_id=claim.claim_id, claim_text=claim.text, turns=[],
                                  evidence=[], stop_reason="error", rounds_completed=0)
            sub = sub_judge(debate, tracer=cctx.tracer, run_id=cctx.run_id)  # rule, no LLM
        result = ClaimResult(claim=claim, debate=debate, sub_verdict=sub, tokens=meter.total,
                             seconds=round(time.perf_counter() - started, 1),
                             error=claim_error)
        verdict = main_judge([result], post_id=claim.post_id, post_date=date,
                             tracer=cctx.tracer, run_id=cctx.run_id, model=model).claims[0]

    return NoSkepticResult(
        claim_id=claim.claim_id, debate=debate, sub_verdict=sub, verdict=verdict,
        searches=sum(cctx.budget.used.values()), input_tokens=meter.input_tokens,
        output_tokens=meter.output_tokens, llm_calls=meter.calls,
        seconds=round(time.perf_counter() - t0, 1), error=error)


def _demo() -> None:
    import sys

    from src.agents.debate import averitec_setup, print_debate

    if len(sys.argv) != 2 or not sys.argv[1].isdigit():
        print("usage: uv run python -m src.baselines.no_skeptic <averitec dev index>")
        raise SystemExit(1)
    idx = int(sys.argv[1])
    item, claim, ctx, tracer = averitec_setup(idx, f"no_skeptic_{idx}")
    ctx.budgets = ctx.budgets.model_copy(update={"tools": ctx.budgets.tools.model_copy(
        update={"allowed_search_tools": ["web_search"]})})  # scored runs: knowledge store only
    r = run_no_skeptic(claim, ctx)
    print_debate(claim, r.debate)
    v = r.verdict
    print(f"\n{v.label} (confidence {v.confidence}, decided by {v.decided_by}; sub-judge "
          f"{v.sub_judge_label})\n{v.reasoning}")
    print(f"searches={r.searches} tokens={r.tokens:,} calls={r.llm_calls} time={r.seconds}s")
    print(f"(gold label, for you only: {item.gold.label})\nTrace: {tracer.path}")


if __name__ == "__main__":
    _demo()
