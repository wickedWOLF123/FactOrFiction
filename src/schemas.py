"""Shared data contracts (Pydantic).

Two kinds of models live here:
  * LLM output schemas: what an agent returns via `client.responses.parse(text_format=...)`.
    Keep these simple: every field required, no defaults, so they stay valid strict schemas.
  * Records built by our code (Post, Claim, TraceEvent): ids, dates, bookkeeping.

This file grows one agent at a time. Treat changes as API changes for the team: add fields,
don't rename or remove them without telling everyone.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:10]}"


def utcnow() -> datetime:
    return datetime.now(UTC)


# --------------------------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------------------------


class Post(BaseModel):
    """What a user forwarded, or one eval item. Text-only for now (Media Agent comes later)."""

    model_config = ConfigDict(extra="forbid")

    post_id: str = Field(default_factory=lambda: new_id("post"))
    text: str
    # Cutoff for the pre-claim-date filter. Eval items set it; None means "today" (live posts).
    claim_date: date | None = None
    source: str = "live"  # "live" | "averitec" | "claimreview2024" | ...


# --------------------------------------------------------------------------------------------
# Claim Finder
# --------------------------------------------------------------------------------------------


class ExtractedClaim(BaseModel):
    """One claim as the Claim Finder LLM writes it (structured output)."""

    model_config = ConfigDict(extra="forbid")

    claim: str = Field(
        description="One standalone, checkable factual claim in English. Resolve pronouns and "
        "vague references using the post, so it makes sense without the post."
    )
    original_span: str = Field(
        description="The exact words from the post this claim comes from, copied verbatim."
    )


class ClaimFinderOutput(BaseModel):
    """Structured output of the Claim Finder."""

    model_config = ConfigDict(extra="forbid")

    claims: list[ExtractedClaim] = Field(
        description="Check-worthy factual claims, most important first. Empty if there are none."
    )
    skipped: list[str] = Field(
        description="Short notes on parts of the post that were NOT turned into claims "
        "(opinions, predictions, questions, jokes, unverifiable personal stories)."
    )


class Claim(BaseModel):
    """A claim record used by the rest of the pipeline."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(default_factory=lambda: new_id("clm"))
    post_id: str
    text: str
    original_span: str
    claim_date: date | None = None  # inherited from the Post
    rank: int = Field(ge=0)  # 0 = most important


# --------------------------------------------------------------------------------------------
# Usage + tracing
# --------------------------------------------------------------------------------------------


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class TraceEvent(BaseModel):
    """One line in traces/*.jsonl. Flat so `pd.read_json(path, lines=True)` gives a table.

    Like the Week 6 lab: record meaningful steps (calls, outcomes, errors, stop reasons),
    never hidden reasoning or raw page text.
    """

    ts: datetime = Field(default_factory=utcnow)
    run_id: str
    event: str  # "llm_call" | "tool_call" | "stop" | "error" | ...
    agent: str | None = None
    model: str | None = None
    status: str = "ok"  # "ok" | "error"
    latency_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    data: dict[str, Any] = Field(default_factory=dict)
