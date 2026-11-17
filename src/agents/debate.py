"""One claim's debate as a plain loop (the LangGraph debate subgraph will wrap this).

    round 1     both sides plan searches (neither sees the other) -> search_and_read
                stop "no_evidence" if nothing was found
    round 2..N  both sides see ALL evidence, argue, pick targets, plan rebuttal searches
                stop "concede" if either side concedes (before spending its searches)
    closing     both sides make a final argument, no searches   -> stop "max_rounds"

Within a round both sides plan from the same evidence, then both searches run, so neither
side gets to react to the other's new evidence first. The evidence pool is shared: the
Reader is neutral, so a Skeptic search can surface quotes the Supporter uses.

Try it on an AVeriTeC claim (uses the knowledge store, see docs/averitec_setup.md):
    uv run python -m src.agents.debate 0
"""

from __future__ import annotations

from src.agents.debater import debater_turn
from src.schemas import Claim, DebateResult, DebateTurnRecord, EvidenceQuote, Side, TraceEvent
from src.tools import guard
from src.tools.evidence_store import EvidenceStore
from src.tools.research import search_and_read

SIDE_ORDER: tuple[Side, ...] = ("supporter", "skeptic")


def run_debate(
    claim: Claim,
    ctx: guard.ToolContext,
    *,
    store: EvidenceStore | None = None,
    max_rounds: int | None = None,
    model: str | None = None,
) -> DebateResult:
    """Run the debate for one claim. `ctx` carries run id, claim date, budget and tracer;
    its role is replaced per side."""
    budget = ctx.budgets.debate
    max_rounds = max_rounds or budget.max_rounds
    evidence: list[EvidenceQuote] = []
    turns: list[DebateTurnRecord] = []
    seen_urls: set[str] = set()

    def finish(stop_reason: str, rounds_completed: int) -> DebateResult:
        if ctx.tracer is not None:
            ctx.tracer.emit(TraceEvent(run_id=ctx.run_id, event="stop", agent="debate", data={
                "claim_id": claim.claim_id, "stop_reason": stop_reason,
                "rounds_completed": rounds_completed, "n_evidence": len(evidence),
                "n_by_side": {s: sum(e.found_by == s for e in evidence) for s in SIDE_ORDER},
                "concessions": [t.side for t in turns if t.concede],
            }))
        return DebateResult(claim_id=claim.claim_id, claim_text=claim.text, turns=turns,
                            evidence=evidence, stop_reason=stop_reason,
                            rounds_completed=rounds_completed)

    def turn(side: Side, round_: int, phase: str, max_queries: int) -> DebateTurnRecord:
        return debater_turn(side, claim, round=round_, max_rounds=max_rounds, phase=phase,
                            max_queries=max_queries, evidence=list(evidence),
                            history=list(turns), tracer=ctx.tracer, run_id=ctx.run_id,
                            model=model)

    for round_ in range(1, max_rounds + 1):
        phase = "opening" if round_ == 1 else "rebuttal"
        planned = [turn(side, round_, phase, budget.searches_per_agent_per_round)
                   for side in SIDE_ORDER]
        turns.extend(planned)
        if any(t.concede for t in planned):
            return finish("concede", round_ - 1)

        for t in planned:
            new = search_and_read(claim, t.queries, ctx.as_role(t.side, round_),
                                  rebuts=t.targets, seen_urls=seen_urls, store=store)
            t.n_evidence_found = len(new)
            evidence.extend(new)
        if round_ == 1 and not evidence:
            return finish("no_evidence", 1)

    turns.extend(turn(side, max_rounds, "closing", 0) for side in SIDE_ORDER)
    return finish("max_rounds", max_rounds)


def _demo() -> None:
    import os
    import sys
    import time

    from src import llm
    from src.eval.averitec import load_averitec
    from src.tracing import Tracer

    if len(sys.argv) != 2 or not sys.argv[1].isdigit():
        print("usage: uv run python -m src.agents.debate <averitec dev index, e.g. 0>")
        raise SystemExit(1)
    os.environ["LOCAL_SEARCH"] = "true"  # AVeriTeC claims search their own knowledge store
    idx = int(sys.argv[1])
    item = next((it for it in load_averitec() if it.ks_claim_id == idx), None)
    if item is None:
        raise SystemExit(f"{idx} is not in the 200-claim subset")

    claim = Claim(post_id=item.post.post_id, text=item.post.text, original_span=item.post.text,
                  claim_date=item.post.claim_date, rank=0)
    tracer = Tracer.new(f"debate_{idx}")
    ctx = guard.ToolContext(run_id=f"debate-{idx}", claim_id=claim.claim_id, role="supporter",
                            claim_date=claim.claim_date, ks_claim_id=idx, tracer=tracer)
    t0 = time.perf_counter()
    result = run_debate(claim, ctx, store=EvidenceStore())

    print(f"Claim [{idx}]: {claim.text}  ({claim.claim_date})\nModel: {llm.default_model()}\n")
    for t in result.turns:
        print(f"--- round {t.round} {t.phase} | {t.side}"
              f"{' | CONCEDES' if t.concede else ''}")
        print(f"  {t.argument}")
        for q in t.queries:
            print(f"  search {q.tool}: {q.query!r}")
        if t.targets:
            print(f"  targets: {', '.join(t.targets)}")
        if t.queries:
            print(f"  -> {t.n_evidence_found} quote(s) kept")
    print(f"\nEvidence ({len(result.evidence)}):")
    for e in result.evidence:
        print(f"  {e.evidence_id} [{e.stance}] by {e.found_by} r{e.round}: {e.quote[:110]}")
        print(f"      {e.url}")
    print(f"\nstop_reason={result.stop_reason}  rounds={result.rounds_completed}  "
          f"time={time.perf_counter() - t0:.0f}s")
    print(f"(gold label, for you only: {item.gold.label})")
    print(f"Trace: {tracer.path}")


if __name__ == "__main__":
    _demo()
