"""The single-agent baseline on a post the web app already checked, for the side-by-side view.

    out = single_agent_post(claims, media, run_id="run_ab12", tracer=tracer)
    out["overall_label"], out["claims"][0]["label"], out["stats"]["tokens"]

The baseline checks one claim at a time, so it gets the claims our Claim Finder already found
(both systems judge the same claims). Each claim is one `run_single_agent()` call with its own
search budget; claims run in parallel, like the claim branches of our graph. The overall label
comes from the same code rule as ours (`report.overall_label`).

The returned dict is the front end's `BaselineResult` (web/src/api/types.ts).
"""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor

from src import llm
from src.agents.report import overall_label
from src.baselines.single_agent import ROLE, SingleAgentResult, run_single_agent
from src.schemas import Claim, MediaItem
from src.tools import guard
from src.tracing import Tracer


def _error_name(text: str | None) -> str | None:
    """Only the error's name: the full text can hold request details and stays in the trace."""
    if not text:
        return None
    match = re.match(r"[A-Za-z_][A-Za-z0-9_.]*", text)
    return match.group(0) if match else "error"


def _claim_row(result: SingleAgentResult) -> dict:
    row = result.model_dump(mode="json")
    row["tokens"] = result.tokens
    row["error"] = _error_name(result.error)
    return row


def single_agent_post(
    claims: list[Claim],
    media: list[MediaItem] | None = None,
    *,
    run_id: str,
    tracer: Tracer | None = None,
) -> dict:
    """Run the single agent on every claim of one post. Never raises (the agent does not)."""
    total = llm.TokenMeter()
    started = time.perf_counter()

    def check(claim: Claim) -> SingleAgentResult:
        ctx = guard.ToolContext(run_id=run_id, claim_id=claim.claim_id, role=ROLE,
                                claim_date=claim.claim_date, tracer=tracer)
        return run_single_agent(claim, ctx, meter=llm.TokenMeter(parent=total), media=media)

    with ThreadPoolExecutor(max_workers=max(1, len(claims))) as pool:
        results = list(pool.map(check, claims))

    return {
        "overall_label": overall_label([r.label for r in results]),
        "claims": [_claim_row(r) for r in results],
        "stats": {
            "seconds": round(time.perf_counter() - started, 1), "tokens": total.total,
            "input_tokens": total.input_tokens, "output_tokens": total.output_tokens,
            "llm_calls": total.calls, "searches": sum(r.searches for r in results),
            "model": llm.default_model(),
        },
    }
