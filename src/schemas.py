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
from typing import Any, Literal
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
    # AVeriTeC only: the claim's position in the FULL dev.json (0-based). Picks the knowledge-
    # store file <idx>.json when LOCAL_SEARCH=true. None for live posts.
    ks_claim_id: int | None = None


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
# Search tools
# --------------------------------------------------------------------------------------------

ToolName = Literal["web_search", "wikipedia_search", "scholar_search"]


class SearchQuery(BaseModel):
    """One search a debater asks for (part of the debaters' structured output)."""

    model_config = ConfigDict(extra="forbid")

    tool: ToolName = Field(
        description="web_search for news and general web pages; wikipedia_search for "
        "background facts about people, places, organizations and events; scholar_search "
        "for scientific or health research."
    )
    query: str = Field(description="A short search-engine query (3-10 words).")
    purpose: str = Field(description="One short sentence: what this search should find.")


class SearchResult(BaseModel):
    """One hit from any backend. `content` holds page text when the backend gives it
    (Tavily raw content, AVeriTeC knowledge-store sentences, Wikipedia revision text,
    Semantic Scholar abstract); otherwise the page fetcher fills it in."""

    url: str
    title: str = ""
    snippet: str = ""
    content: str | None = None
    published_date: date | None = None
    source_tool: str  # ToolName
    backend: str  # "tavily" | "knowledge_store" | "wikipedia" | "semantic_scholar" | "fake"
    query: str
    rank: int = 0


# --------------------------------------------------------------------------------------------
# Evidence Reader
# --------------------------------------------------------------------------------------------

Stance = Literal["supports", "refutes", "context"]


class ReaderQuote(BaseModel):
    """One quote as the Evidence Reader LLM returns it (structured output)."""

    model_config = ConfigDict(extra="forbid")

    source_id: int = Field(description="The number of the source the quote comes from.")
    quote: str = Field(
        description="An exact, verbatim excerpt from that source (1-3 sentences, under 60 "
        "words). Copy it character for character; do not paraphrase or join distant parts."
    )
    stance: Stance = Field(
        description="supports or refutes the claim, or context if it is relevant background "
        "that does neither."
    )
    note: str = Field(description="One short sentence: why this quote matters for the claim.")


class ReaderOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    quotes: list[ReaderQuote] = Field(
        description="The most useful quotes for checking the claim. Empty if no source is "
        "relevant."
    )


class EvidenceQuote(BaseModel):
    """A piece of evidence with a permanent id. Kept for the whole run (judges, Report agent,
    Citation Check) and saved to the cross-run evidence store."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str = Field(default_factory=lambda: new_id("ev"))
    claim_id: str
    claim_text: str
    quote: str
    url: str
    title: str = ""
    published_date: date | None = None
    stance: Stance
    note: str = ""
    found_by: str  # "supporter" | "skeptic" | "single_agent" | ...
    round: int = Field(ge=1)
    source_tool: str
    backend: str
    query: str
    rebuts: list[str] = Field(default_factory=list)  # opponent evidence_ids this round targets
    verbatim: bool = True  # quote was found word-for-word in the source text
    run_id: str = "adhoc"
    created_at: datetime = Field(default_factory=utcnow)


# --------------------------------------------------------------------------------------------
# Debate (Supporter vs Skeptic)
# --------------------------------------------------------------------------------------------

Side = Literal["supporter", "skeptic"]
Phase = Literal["opening", "rebuttal", "closing"]
StopReason = Literal["no_evidence", "concede", "max_rounds"]


class DebaterTurn(BaseModel):
    """One debater call, as the LLM writes it (structured output). `concede` comes after
    `argument` so the model reasons before deciding."""

    model_config = ConfigDict(extra="forbid")

    argument: str = Field(
        description="2-4 sentences making your case from the evidence shown, citing evidence "
        "IDs in square brackets. In the opening round (no evidence yet), say what you expect "
        "to find and why."
    )
    queries: list[SearchQuery] = Field(
        description="Searches to run this round (at most the number allowed in the input). "
        "Empty when no searches are allowed."
    )
    targets: list[str] = Field(
        description="Evidence IDs found by the OTHER side that your argument and searches "
        "challenge. Empty in the opening round."
    )
    concede: bool = Field(
        description="True only if the evidence clearly settles the claim against your side."
    )


class DebateTurnRecord(BaseModel):
    """A debater turn as the rest of the pipeline sees it (built by code)."""

    model_config = ConfigDict(extra="forbid")

    side: Side
    round: int = Field(ge=1)
    phase: Phase
    argument: str
    queries: list[SearchQuery] = Field(default_factory=list)  # after the budget cut
    targets: list[str] = Field(default_factory=list)  # only ids that exist and are opponent's
    concede: bool = False
    n_evidence_found: int = 0  # quotes the Reader kept from this turn's searches


class DebateResult(BaseModel):
    """Everything one claim's debate produced. Input to the Sub-judge."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str
    claim_text: str
    turns: list[DebateTurnRecord]
    evidence: list[EvidenceQuote]
    stop_reason: StopReason
    rounds_completed: int = Field(ge=0)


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
