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
from typing import Any, Literal, get_args
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:10]}"


def utcnow() -> datetime:
    return datetime.now(UTC)


# --------------------------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------------------------


MediaKind = Literal["image", "audio", "video"]


class MediaItem(BaseModel):
    """One file forwarded with a post. Only a local path, never the bytes: the post is
    serialized into checkpoints, data/web_runs/*.json and the browser."""

    model_config = ConfigDict(extra="forbid")

    kind: MediaKind
    path: str  # local file; relative paths are relative to the repo root
    mime: str  # from the file's content (magic bytes), not from what a client claimed


class Post(BaseModel):
    """What a user forwarded, or one eval item: text plus optional images / audio / video
    (read by the Media Agent before the Claim Finder)."""

    model_config = ConfigDict(extra="forbid")

    post_id: str = Field(default_factory=lambda: new_id("post"))
    text: str
    # Cutoff for the pre-claim-date filter. Eval items set it; None means "today" (live posts).
    claim_date: date | None = None
    source: str = "live"  # "live" | "averitec" | "claimreview2024" | ...
    # AVeriTeC only: the claim's position in the FULL dev.json (0-based). Picks the knowledge-
    # store file <idx>.json when LOCAL_SEARCH=true. None for live posts.
    ks_claim_id: int | None = None
    media: list[MediaItem] = Field(default_factory=list)


# --------------------------------------------------------------------------------------------
# Media Agent
# --------------------------------------------------------------------------------------------


class ImageReading(BaseModel):
    """What the Media Agent LLM writes for one image (structured output)."""

    model_config = ConfigDict(extra="forbid")

    visible_text: str = Field(
        description="All text visible in the image, copied exactly as written (same words, "
        "spelling and line order). Empty string if there is no text.")
    description: str = Field(
        description="1-3 plain sentences on what the image shows (objects, setting, actions, "
        "charts). No names of people recognised from their faces, no judgement on whether "
        "the image is real, edited or AI-made.")


class MediaNote(BaseModel):
    """What the Media Agent produced for one MediaItem (built by code)."""

    model_config = ConfigDict(extra="forbid")

    kind: MediaKind
    visible_text: str = ""  # image: text read from it, verbatim
    description: str = ""  # image: what it shows (context, not a source of claims)
    transcript: str = ""  # audio / video: the speech
    language: str | None = None  # audio: detected language code
    seconds: float | None = None  # audio: full length of the file
    truncated: bool = False  # audio: only the first max_audio_seconds were transcribed
    error: str | None = None  # this item could not be read (the run goes on without it)

    @property
    def ok(self) -> bool:
        return self.error is None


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
# token_budget / time_budget: the claim ran out of budget before the last round;
# error: the claim's branch failed and was degraded to a Not Enough Evidence verdict.
StopReason = Literal["no_evidence", "concede", "max_rounds", "token_budget", "time_budget",
                     "error"]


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
# Sub-judge (one per claim)
# --------------------------------------------------------------------------------------------

# AVeriTeC spelling, used everywhere a verdict appears.
Label = Literal[
    "Supported", "Refuted", "Not Enough Evidence", "Conflicting Evidence/Cherrypicking"]
LABELS: tuple[Label, ...] = get_args(Label)
StrongerSide = Literal["supporter", "skeptic", "both", "neither"]


class EvidenceReview(BaseModel):
    """The Sub-judge's own view of one evidence quote (the Reader's stance can be wrong)."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    relevance: Literal["direct", "partial", "irrelevant"] = Field(
        description="direct: speaks to the claim's specific who/what/when/number; partial: "
        "related but does not settle it; irrelevant: about something else."
    )
    stance: Stance = Field(description="Your own reading: supports, refutes, or context.")
    reliability: Literal["reliable", "unclear", "unreliable"] = Field(
        description="unreliable for satire, parody, known fake-news sites, anonymous posts, "
        "or sources not about real events (hypothetical scenarios, exercises, simulations)."
    )
    note: str = Field(description="One short sentence on why.")


class LabelWeights(BaseModel):
    """Points out of 100 spread over the four labels (code rescales to exactly 100)."""

    model_config = ConfigDict(extra="forbid")

    supported: int
    refuted: int
    not_enough_evidence: int
    conflicting_evidence_cherrypicking: int

    def as_dict(self) -> dict[Label, int]:
        return dict(zip(LABELS, (self.supported, self.refuted, self.not_enough_evidence,
                                 self.conflicting_evidence_cherrypicking), strict=True))


class SubJudgeOutput(BaseModel):
    """What the Sub-judge LLM writes. Field order is the reasoning order: review each quote,
    say which side was stronger, explain, and only then give weights."""

    model_config = ConfigDict(extra="forbid")

    evidence_review: list[EvidenceReview] = Field(
        description="One entry per evidence quote in the input, in input order."
    )
    stronger_side: StrongerSide = Field(
        description="Whose evidence is stronger overall: supporter, skeptic, both (strong "
        "evidence on each side), or neither (no side has relevant, reliable evidence)."
    )
    reasoning: str = Field(
        description="2-4 sentences explaining the verdict, citing evidence IDs in square "
        "brackets."
    )
    label_weights: LabelWeights = Field(
        description="Points out of 100 over the four labels, showing how confident you are "
        "in each."
    )
    key_evidence_ids: list[str] = Field(
        description="The 1-3 evidence IDs the verdict rests on most. Empty only if there "
        "are none."
    )


class SubJudgeVerdict(BaseModel):
    """One claim's sub-judge verdict as the pipeline sees it (built by code). Input to the
    Main Judge, which makes the final call."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str
    claim_text: str
    evidence_review: list[EvidenceReview]  # only ids that exist, one per id
    stronger_side: StrongerSide
    reasoning: str
    weights: dict[Label, int]  # sums to exactly 100
    top_label: Label  # highest weight (ties: first in LABELS order); a hint, not final
    key_evidence_ids: list[str]  # only ids that exist
    side_label_mismatch: bool  # stronger_side doesn't match top_label (neutral-label bias check)
    decided_by: Literal["llm", "rule"]  # rule = no evidence, no LLM call
    stop_reason: StopReason  # copied from the debate


# --------------------------------------------------------------------------------------------
# Main Judge (one per post)
# --------------------------------------------------------------------------------------------


class ClaimResult(BaseModel):
    """Everything one claim's branch (debate -> sub-judge) produced. `error` is set when the
    branch failed and was degraded to a rule verdict."""

    model_config = ConfigDict(extra="forbid")

    claim: Claim
    debate: DebateResult
    sub_verdict: SubJudgeVerdict
    tokens: int = 0
    seconds: float = 0.0
    error: str | None = None


class CrossClaimFinding(BaseModel):
    """One link the Main Judge sees BETWEEN claims (structured output)."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["shared_evidence", "contradiction", "dependency", "other"] = Field(
        description="shared_evidence: a quote found for one claim also bears on another; "
        "contradiction: two claims cannot both be true; dependency: one claim is only true "
        "if another is."
    )
    claim_numbers: list[int] = Field(description="The claim numbers involved (two or more).")
    evidence_refs: list[str] = Field(
        description="Evidence references like E3 that show the link. May be empty."
    )
    note: str = Field(description="One short sentence: what the link is and why it matters.")


class MainClaimDecision(BaseModel):
    """The Main Judge's final call on one claim (structured output). `stronger_side` and
    `reasoning` come before `label` so the model reasons before it decides."""

    model_config = ConfigDict(extra="forbid")

    claim_number: int
    stronger_side: StrongerSide = Field(
        description="Whose evidence is stronger for this claim, after cross-referencing."
    )
    reasoning: str = Field(
        description="1-3 sentences, citing evidence references like [E3]. Say so if you "
        "disagree with the sub-judge."
    )
    label: Label
    confidence: int = Field(description="0-100: how sure you are of the label.")
    key_evidence_refs: list[str] = Field(
        description="The 1-3 evidence references the label rests on most. Empty only if "
        "there is no evidence."
    )


class MainJudgeOutput(BaseModel):
    """What the Main Judge LLM writes: cross-claim links first, then one decision per claim."""

    model_config = ConfigDict(extra="forbid")

    cross_claim_findings: list[CrossClaimFinding] = Field(
        description="Links between claims. Empty when the claims are independent or there "
        "is only one claim."
    )
    decisions: list[MainClaimDecision] = Field(
        description="Exactly one entry per claim, in claim order."
    )


class CrossClaimLink(BaseModel):
    """A CrossClaimFinding after code mapped numbers/references back to real ids."""

    model_config = ConfigDict(extra="forbid")

    kind: str
    claim_ids: list[str]
    evidence_ids: list[str]
    note: str


class FinalClaimVerdict(BaseModel):
    """The final verdict for one claim (built by code)."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str
    claim_text: str
    label: Label
    confidence: int = Field(ge=0, le=100)
    stronger_side: StrongerSide
    reasoning: str  # cites real evidence ids
    key_evidence_ids: list[str]
    sub_judge_label: Label
    overrode_sub_judge: bool  # computed by code: label != sub_judge_label
    # llm = Main Judge call; rule = no evidence anywhere, no call; fallback = the call failed
    # or skipped this claim, so the sub-judge's top label stands; human = set in review.
    decided_by: Literal["llm", "rule", "fallback", "human"]


class MainJudgeVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    post_id: str
    cross_claim: list[CrossClaimLink]
    claims: list[FinalClaimVerdict]


# --------------------------------------------------------------------------------------------
# Report agent (Writer), Citation Check, Gate, human review
# --------------------------------------------------------------------------------------------

OverallLabel = Literal[
    "Supported", "Refuted", "Not Enough Evidence", "Conflicting Evidence/Cherrypicking",
    "Opinion"]


class WriterClaimLine(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_number: int
    reason: str = Field(
        description="One plain sentence (under 30 words) on why the claim got its label, "
        "citing one or two evidence references like [E3]."
    )
    detail: str = Field(
        description="For fact-checkers: 2-4 sentences on what was checked and what the "
        "evidence shows, citing evidence references like [E3] for every factual statement. "
        "Do not state the label: code adds it."
    )


class WriterOutput(BaseModel):
    """What the Writer LLM writes. Labels are NOT here: code sets them."""

    model_config = ConfigDict(extra="forbid")

    why: str = Field(
        description="One plain sentence (under 30 words, no jargon) a grandparent would "
        "understand: why the post got its overall label. No evidence references here."
    )
    strongest_evidence_ref: str = Field(
        description="The single evidence reference (like E3) that best backs the overall "
        "label. Empty string if there is no evidence."
    )
    claim_lines: list[WriterClaimLine] = Field(description="One entry per claim, in order.")
    links: str = Field(
        description="One or two sentences on the links between claims listed in the input, "
        "citing evidence references. Empty string if the input lists none."
    )


class ReportClaimRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str
    claim_text: str
    label: Label
    reason: str
    evidence_ids: list[str]


class Report(BaseModel):
    """What the user gets. Built by code from the Main Judge verdict + the Writer's text."""

    model_config = ConfigDict(extra="forbid")

    post_id: str
    overall_label: OverallLabel  # code rule over the per-claim labels, never the LLM
    headline: str  # parent-facing phrase for the overall label
    why: str
    strongest_source: str  # URL, or "" when there is no evidence
    strongest_evidence_id: str | None = None
    claim_rows: list[ReportClaimRow]
    full_report: str  # cites real evidence ids
    written_by: Literal["llm", "template"]  # template = Writer failed or nothing to write

    @property
    def plain_answer(self) -> str:
        lines = [self.headline, self.why]
        if self.strongest_source:
            lines.append(f"Source: {self.strongest_source}")
        return "\n".join(lines)


class CitationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    where: str  # "claim 2 row" | "full_report" | "strongest"
    # unknown_id: cited id doesn't exist; wrong_claim: a row cites another claim's quote
    # (allowed for cross-references, so not blocking); not_verbatim: the Reader's quote
    # failed the word-for-word check; no_citation: a verdict row with no evidence;
    # quote_not_at_url / url_unreachable: only when quotes are re-fetched.
    problem: Literal["unknown_id", "wrong_claim", "not_verbatim", "no_citation",
                     "quote_not_at_url", "url_unreachable"]
    blocking: bool


class CitationCheckResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool  # no blocking issues
    n_cited: int
    issues: list[CitationIssue]
    refetched: bool = False  # quotes were re-checked against the live page


class GateDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    deliver: bool
    reasons: list[str]  # why it needs human review; empty when deliver is True


class HumanReview(BaseModel):
    """What the reviewer sent back when the graph resumed from interrupt()."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["approve", "edit", "reject"]
    labels: dict[str, Label] = Field(default_factory=dict)  # claim_id -> corrected label
    note: str = ""
    reviewer: str = "human"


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
