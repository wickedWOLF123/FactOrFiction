"""Small helpers shared by the baselines and the eval runner."""

from __future__ import annotations

from src.config import Budgets
from src.schemas import Claim, Post
from src.tools import guard


def claim_from_post(post: Post) -> Claim:
    """The claim exactly as given (AVeriTeC scoring skips the Claim Finder). The id is stable,
    so traces of repeated runs line up."""
    return Claim(post_id=post.post_id, text=post.text, original_span=post.text,
                 claim_date=post.claim_date, rank=0, claim_id=f"clm-{post.post_id}")


def fresh_context(
    template: guard.ToolContext, *, role: str, run_id: str | None = None,
    per_round: int | None = None, budgets: Budgets | None = None,
) -> guard.ToolContext:
    """A new ToolContext for the same claim with its OWN search budget and seen-pages set (the
    template's are not shared). `per_round` sets the searches allowed per round."""
    budgets = budgets or template.budgets
    return guard.ToolContext(
        run_id=run_id or template.run_id, claim_id=template.claim_id, role=role,
        claim_date=template.claim_date, ks_claim_id=template.ks_claim_id,
        tracer=template.tracer, budgets=budgets,
        budget=guard.SearchBudget(per_round) if per_round else None)
