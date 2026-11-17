"""Citation Check: plain code, no LLM. Runs on the finished Report.

    every cited evidence id exists                         (blocking)
    no leftover E-reference the Writer made up             (blocking)
    the quote passed the Reader's word-for-word check      (blocking)
    every verdict row except Not Enough Evidence cites something   (blocking)
    a row cites a quote found for another claim            (noted, not blocking: the Main
                                                            Judge may cross-reference)
    refetch=True: the quote is still on the page at its URL (blocking if the page loads and
                  the quote is gone; an unreachable page is only noted)
"""

from __future__ import annotations

from src.agents.debater import EVIDENCE_ID
from src.agents.refs import REF
from src.schemas import (
    CitationCheckResult,
    CitationIssue,
    EvidenceQuote,
    Report,
    SearchResult,
    TraceEvent,
)
from src.tools import guard
from src.tools.text import normalize_ws
from src.tracing import Tracer

AGENT = "citation_check"


def check_citations(
    report: Report,
    evidence: list[EvidenceQuote],
    *,
    refetch: bool = False,
    ctx: guard.ToolContext | None = None,
    tracer: Tracer | None = None,
    run_id: str = "adhoc",
) -> CitationCheckResult:
    """`evidence` is every quote of the post. `ctx` is needed only for `refetch`."""
    by_id = {e.evidence_id: e for e in evidence}
    issues: list[CitationIssue] = []
    cited: dict[str, str] = {}  # evidence id -> first place it was cited

    def cite(eid: str, where: str) -> None:
        if eid not in by_id:
            issues.append(CitationIssue(evidence_id=eid, where=where, problem="unknown_id",
                                        blocking=True))
        else:
            cited.setdefault(eid, where)

    for n, row in enumerate(report.claim_rows, start=1):
        where = f"claim {n} row"
        ids = list(dict.fromkeys([*row.evidence_ids, *EVIDENCE_ID.findall(row.reason)]))
        for eid in ids:
            cite(eid, where)
            if eid in by_id and by_id[eid].claim_id != row.claim_id:
                issues.append(CitationIssue(evidence_id=eid, where=where,
                                            problem="wrong_claim", blocking=False))
        for ref in REF.findall(row.reason):
            issues.append(CitationIssue(evidence_id=f"E{ref}", where=where,
                                        problem="unknown_id", blocking=True))
        if row.label != "Not Enough Evidence" and not any(i in by_id for i in ids):
            issues.append(CitationIssue(evidence_id="", where=where, problem="no_citation",
                                        blocking=True))
    for eid in dict.fromkeys(EVIDENCE_ID.findall(report.full_report)):
        cite(eid, "full_report")
    for ref in dict.fromkeys(REF.findall(report.full_report)):
        issues.append(CitationIssue(evidence_id=f"E{ref}", where="full_report",
                                    problem="unknown_id", blocking=True))
    if report.strongest_evidence_id:
        cite(report.strongest_evidence_id, "strongest")

    for eid, where in cited.items():
        if not by_id[eid].verbatim:
            issues.append(CitationIssue(evidence_id=eid, where=where, problem="not_verbatim",
                                        blocking=True))
    if refetch and ctx is not None:
        for eid, where in cited.items():
            e = by_id[eid]
            page = guard.fill_content(
                SearchResult(url=e.url, source_tool=e.source_tool, backend=e.backend,
                             query=e.query), ctx)
            if page is None:
                issues.append(CitationIssue(evidence_id=eid, where=where,
                                            problem="url_unreachable", blocking=False))
            elif normalize_ws(e.quote) not in normalize_ws(page.content or ""):
                issues.append(CitationIssue(evidence_id=eid, where=where,
                                            problem="quote_not_at_url", blocking=True))

    result = CitationCheckResult(passed=not any(i.blocking for i in issues),
                                 n_cited=len(cited), issues=issues,
                                 refetched=refetch and ctx is not None)
    if tracer is not None:
        tracer.emit(TraceEvent(
            run_id=run_id, event="citation_check", agent=AGENT,
            status="ok" if result.passed else "error",
            data={"post_id": report.post_id, "passed": result.passed, "n_cited": len(cited),
                  "refetched": result.refetched,
                  "issues": [i.model_dump() for i in issues]}))
    return result
