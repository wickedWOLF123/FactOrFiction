"""Majority-vote baseline: 3 single agents work on the claim at the same time and vote.

    voter 1 (3 searches) --+
    voter 2 (3 searches) --+--> label with 2+ votes wins, otherwise Not Enough Evidence
    voter 3 (2 searches) --+

Same total budget as our system: 3 + 3 + 2 = 8 searches. Each voter is a full single agent
(src/baselines/single_agent.py) with its own search budget and read-pages set, and a token
cap of 20K (3 x 20K = the claim's 60K). All voters share the claim's clock. Every LLM call of
every voter also counts into the claim's TokenMeter.

Vote rules:
  * a failed voter (its thread raised, or it crashed before it had any verdict) is left out
    and logged (`voter_failed`)
  * among the voters left, a label with 2+ votes wins
  * otherwise (a split, or fewer than 2 voters left) the label is Not Enough Evidence and a
    `vote_split` event is logged
"""

from __future__ import annotations

import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from pydantic import BaseModel, ConfigDict

from src import llm
from src.baselines.common import fresh_context
from src.baselines.single_agent import ROLE, SingleAgentResult, run_single_agent
from src.schemas import Claim, Label, MediaItem, TraceEvent
from src.tools import guard

VOTER_SEARCHES = (3, 3, 2)  # searches per voter, 8 in total
VOTER_TOKENS = 20_000  # token cap per voter


class Vote(BaseModel):
    """One voter's outcome. `label` is None for a failed voter (it is not counted)."""

    model_config = ConfigDict(extra="forbid")

    voter: int  # 1-based
    label: Label | None
    confidence: int = 0
    key_evidence_ids: list[str] = []
    stop_reason: str | None = None
    searches: int = 0
    tokens: int = 0
    failed: bool = False
    error: str | None = None


class MajorityVoteResult(SingleAgentResult):
    """Same shape as SingleAgentResult, plus every voter's vote. `rule` says why the vote rule
    (not a 2-vote majority) set the label."""

    rule: Literal["vote_split", "all_voters_failed"] | None = None
    votes: list[Vote]


def _emit(ctx: guard.ToolContext, event: str, status: str = "ok", **data) -> None:
    if ctx.tracer is not None:
        ctx.tracer.emit(TraceEvent(run_id=ctx.run_id, event=event, agent="majority_vote",
                                   status=status, data=data))


def _vote(i: int, outcome: SingleAgentResult | str) -> Vote:
    """`outcome` is the voter's result, or the error text when its thread raised."""
    if isinstance(outcome, str):
        return Vote(voter=i, label=None, failed=True, error=outcome)
    # run_single_agent never raises; a rule verdict plus an error means it crashed before it
    # had a verdict (plan failure, verdict call failure) and its Not Enough Evidence is no vote
    failed = outcome.error is not None and outcome.decided_by == "rule"
    return Vote(
        voter=i, label=None if failed else outcome.label, confidence=outcome.confidence,
        key_evidence_ids=outcome.key_evidence_ids, stop_reason=outcome.stop_reason,
        searches=outcome.searches, tokens=outcome.tokens, failed=failed, error=outcome.error)


def run_majority_vote(
    claim: Claim,
    ctx: guard.ToolContext,
    *,
    searches: tuple[int, ...] = VOTER_SEARCHES,
    voter_tokens: int = VOTER_TOKENS,
    meter: llm.TokenMeter | None = None,
    started: float | None = None,
    model: str | None = None,
    media: list[MediaItem] | None = None,
) -> MajorityVoteResult:
    """Run the voters in parallel and combine their votes.

    ctx      claim date, claim index, tracer and budgets; each voter gets its own copy (own
             SearchBudget and seen_urls, run id `<run_id>-v<n>`)
    meter    the claim's TokenMeter: each voter counts into its own TokenMeter(parent=meter)
    started  time.perf_counter() when the claim's clock began (default: now), shared by voters
    media    the post's images / audio, given to every voter (see single_agent.py)
    """
    t0 = time.perf_counter()
    started = t0 if started is None else started
    claim_meter = meter if meter is not None else llm.TokenMeter()
    budgets = ctx.budgets.model_copy(update={"debate": ctx.budgets.debate.model_copy(
        update={"max_tokens_per_claim": voter_tokens})})

    def voter(i: int, n_searches: int) -> SingleAgentResult:
        # run_single_agent opens its own llm.scope in this thread (a new thread starts with an
        # empty context), with this voter's own TokenMeter feeding the claim's meter.
        return run_single_agent(
            claim, fresh_context(ctx, role=ROLE, run_id=f"{ctx.run_id}-v{i}", budgets=budgets),
            max_searches=n_searches, meter=llm.TokenMeter(parent=claim_meter),
            started=started, model=model, media=media)

    with ThreadPoolExecutor(max_workers=len(searches)) as pool:
        futures = [pool.submit(voter, i, n) for i, n in enumerate(searches, start=1)]
        votes, results = [], []
        for i, future in enumerate(futures, start=1):
            try:
                result = future.result()
            except Exception as exc:  # recovery: this voter is left out
                result = repr(exc)[:300]
            votes.append(_vote(i, result))
            results.append(None if isinstance(result, str) else result)

    for v in votes:
        if v.failed:
            _emit(ctx, "voter_failed", status="error", voter=v.voter, error=v.error)

    counts = Counter(v.label for v in votes if not v.failed)
    majority = next((lab for lab, n in counts.items() if n >= 2), None)
    ok = [v for v in votes if not v.failed]
    if majority is not None:
        winners = [v for v in votes if v.label == majority]
        best = max(winners, key=lambda v: v.confidence)  # first of equals
        label, rule, decided_by = majority, None, "llm"
        confidence = round(sum(v.confidence for v in winners) / len(winners))
        reasoning = results[best.voter - 1].reasoning
        key_ids = list(dict.fromkeys(i for v in winners for i in v.key_evidence_ids))
        stop = winners[0].stop_reason
    else:
        label, decided_by, confidence, key_ids = "Not Enough Evidence", "rule", 0, []
        if ok:
            rule = "vote_split"
            reasoning = "No majority: votes were " + ", ".join(
                f"voter {v.voter} {v.label}" for v in ok) + "."
            _emit(ctx, "vote_split", status="error", claim_id=claim.claim_id,
                  labels=[v.label for v in ok], n_failed=len(votes) - len(ok))
            stop = ok[0].stop_reason
        else:
            rule, reasoning, stop = "all_voters_failed", "Every voter failed.", "error"
    _emit(ctx, "vote", claim_id=claim.claim_id, label=label, decided_by=decided_by,
          votes=[{"voter": v.voter, "label": v.label, "failed": v.failed} for v in votes])

    done = [r for r in results if r is not None]
    errors = [f"voter {v.voter}: {v.error}" for v in votes if v.error]
    return MajorityVoteResult(
        claim_id=claim.claim_id, claim_text=claim.text, label=label, confidence=confidence,
        reasoning=reasoning, key_evidence_ids=key_ids,
        evidence=list({e.evidence_id: e for r in done for e in r.evidence}.values()),
        stop_reason=stop, rounds_completed=max((r.rounds_completed for r in done), default=0),
        searches=sum(v.searches for v in votes), decided_by=decided_by, rule=rule,
        input_tokens=claim_meter.input_tokens, output_tokens=claim_meter.output_tokens,
        llm_calls=claim_meter.calls, seconds=round(time.perf_counter() - t0, 1),
        error="; ".join(errors)[:300] or None, votes=votes)


def _demo() -> None:
    import sys

    from src.agents.debate import averitec_setup
    from src.baselines.common import fresh_context as fresh

    if len(sys.argv) != 2 or not sys.argv[1].isdigit():
        print("usage: uv run python -m src.baselines.majority_vote <averitec dev index>")
        raise SystemExit(1)
    idx = int(sys.argv[1])
    item, claim, ctx, tracer = averitec_setup(idx, f"majority_{idx}")
    ctx.budgets = ctx.budgets.model_copy(update={"tools": ctx.budgets.tools.model_copy(
        update={"allowed_search_tools": ["web_search"]})})  # scored runs: knowledge store only
    result = run_majority_vote(claim, fresh(ctx, role=ROLE))
    print(f"Claim: {claim.text}\n{result.label} (confidence {result.confidence})")
    for v in result.votes:
        print(f"  voter {v.voter}: {v.label} ({v.stop_reason}, {v.searches} searches, "
              f"{v.tokens:,} tokens){' FAILED' if v.failed else ''}")
    print(f"searches={result.searches} tokens={result.tokens:,} time={result.seconds}s")
    print(f"(gold label, for you only: {item.gold.label})\nTrace: {tracer.path}")


if __name__ == "__main__":
    _demo()
