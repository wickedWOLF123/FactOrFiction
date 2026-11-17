"""Glue for one agent's turn: queries -> guarded searches -> page text -> Evidence Reader.

Plain code (no LLM decisions here). The debate graph calls this once per agent per round:

    evidence = search_and_read(claim, plan.queries, ctx.as_role("skeptic", round_=2),
                               rebuts=[opponent evidence_ids])

Pages already read for this claim are remembered in `ctx.seen_urls` (shared by all roles): the
guard marks every page it returns as taken, skips taken pages, and fills their slots with the
next unseen ones.
"""

from __future__ import annotations

from src.agents.evidence_reader import read_sources
from src.schemas import Claim, EvidenceQuote, SearchQuery, SearchResult, TraceEvent
from src.tools import guard
from src.tools.evidence_store import EvidenceStore
from src.tools.search import SearchUnavailable


def search_and_read(
    claim: Claim,
    queries: list[SearchQuery],
    ctx: guard.ToolContext,
    *,
    rebuts: list[str] | None = None,
    seen_urls: set[str] | None = None,
    store: EvidenceStore | None = None,
) -> list[EvidenceQuote]:
    seen = ctx.seen_urls
    seen |= seen_urls or set()
    sources: list[SearchResult] = []
    for q in queries:
        try:
            results = guard.search(q.tool, q.query, ctx)
        except guard.BudgetExceeded:
            break  # extra queries beyond the budget are ignored (logged by the guard)
        except (guard.ToolFailed, SearchUnavailable, guard.ToolPermissionError) as exc:
            _note(ctx, "search_skipped", {"query": q.query, "tool": q.tool, "error": str(exc)})
            continue
        for r in results:  # the guard already dropped pages read earlier in this debate
            filled = guard.fill_content(r, ctx)
            if filled is not None:
                seen.add(filled.url)  # final URL can differ after a redirect
                sources.append(filled)

    evidence = read_sources(
        claim.text, sources, claim_id=claim.claim_id, found_by=ctx.role, round=ctx.round,
        rebuts=rebuts, tracer=ctx.tracer, run_id=ctx.run_id,
    ) if sources else []

    if evidence and store is not None:
        store.add(evidence)
    if seen_urls is not None:
        seen_urls |= seen  # let the caller remember what was read
    return evidence


def _demo() -> None:
    """uv run python -m src.tools.research "claim text" "tool:query" ["tool:query"]
    tools: web_search | wikipedia_search | scholar_search.  Optional env:
    CLAIM_DATE=YYYY-MM-DD (date filter), KS_CLAIM_ID=17 (needed when LOCAL_SEARCH=true)."""
    import os
    import sys
    from datetime import date

    from src.tracing import Tracer

    if len(sys.argv) < 3:
        print(_demo.__doc__)
        raise SystemExit(1)
    claim = Claim(post_id="demo", text=sys.argv[1], original_span=sys.argv[1], rank=0)
    queries = [SearchQuery(tool=a.split(":", 1)[0], query=a.split(":", 1)[1], purpose="demo")
               for a in sys.argv[2:]]
    cd = os.getenv("CLAIM_DATE")
    tracer = Tracer.new("research_demo")
    ctx = guard.ToolContext(run_id="demo", claim_id=claim.claim_id, role="supporter",
                            claim_date=date.fromisoformat(cd) if cd else None,
                            ks_claim_id=os.getenv("KS_CLAIM_ID"), tracer=tracer)
    evidence = search_and_read(claim, queries, ctx, store=EvidenceStore())
    print(f"{len(evidence)} quote(s) for: {claim.text}\n")
    for e in evidence:
        print(f"[{e.stance}] {e.quote}\n    {e.title[:80]} | {e.url} | {e.published_date}"
              f"\n    via {e.source_tool}:{e.query!r}  id={e.evidence_id}\n")
    print(f"Trace: {tracer.path}   Evidence saved to data/evidence.db")


def _note(ctx: guard.ToolContext, event: str, data: dict) -> None:
    if ctx.tracer is not None:
        ctx.tracer.emit(TraceEvent(run_id=ctx.run_id, event=event, agent=ctx.role,
                                   status="error", data={"claim_id": ctx.claim_id, **data}))


if __name__ == "__main__":
    _demo()
