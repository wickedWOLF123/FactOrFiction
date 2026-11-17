"""The guard: every search and page fetch goes through here, for our system AND the baselines.

For each call it enforces, in order:
  1. permissions    the acting role may use this tool (PERMISSIONS table)
  2. budget         searches per agent per round (configs/budgets.yaml)
  3. execution      timeout + retries, backend chosen by LOCAL_SEARCH for web_search
  4. leakage        drop fact-check sites (DEFAME list + config) and results dated after the
                    claim date; undated results follow `unknown_date_policy`
     novelty        drop pages already read for this claim (`ctx.seen_urls`), over-fetching
                    so the freed slots go to the next unseen pages
  5. logging        one `tool_call` trace event with counts of what was dropped and why

Agents never import src.tools.search directly.
"""

from __future__ import annotations

import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from urllib.parse import urlsplit

import httpx
from langsmith import traceable

from src.config import Budgets, load_budgets
from src.schemas import SearchResult, TraceEvent
from src.tools import search as backends
from src.tracing import Tracer

# --------------------------------------------------------------------------------------------
# Permissions
# --------------------------------------------------------------------------------------------

SEARCH_TOOLS = frozenset({"web_search", "wikipedia_search", "scholar_search"})

PERMISSIONS: dict[str, frozenset[str]] = {
    "supporter": SEARCH_TOOLS,
    "skeptic": SEARCH_TOOLS,
    "single_agent": SEARCH_TOOLS,     # baselines get the same tools
    "page_fetcher": frozenset({"fetch_page"}),  # graph code, not an LLM
    "evidence_reader": frozenset(),   # reads only what code hands it
    "claim_finder": frozenset(),
    "sub_judge": frozenset(),
    "main_judge": frozenset(),
    "writer": frozenset(),
}

# --------------------------------------------------------------------------------------------
# Fact-check blocklist (DEFAME: defame/evidence_retrieval/scraping/fact_checking_urls.txt).
# Entries with a path block only that section of the site (e.g. reuters.com/fact-check).
# --------------------------------------------------------------------------------------------

FACT_CHECK_BLOCKLIST: tuple[str, ...] = (
    "snopes.com", "politifact.com", "factcheck.org", "truthorfiction.com", "fullfact.org",
    "leadstories.com", "hoax-slayer.net", "checkyourfact.com", "reuters.com/fact-check",
    "reuters.com/article/fact-check", "apnews.com/APFactCheck", "factcheck.afp.com",
    "poynter.org", "factcheck.ge", "vishvasnews.com", "boomlive.in", "altnews.in",
    "thequint.com/news/webqoof", "factcheck.kz", "data.gesis.org/claimskg/claim_review",
)


def _host(url: str) -> str:
    return (urlsplit(url).hostname or "").lower().removeprefix("www.")


def is_blocked(url: str, extra: tuple[str, ...] | list[str] = ()) -> bool:
    host = _host(url)
    path = urlsplit(url).path.lower()
    for site in (*FACT_CHECK_BLOCKLIST, *extra):
        site = site.lower()
        domain, _, prefix = site.partition("/")
        if host == domain or host.endswith("." + domain):
            if not prefix or path.lstrip("/").startswith(prefix):
                return True
    return False


def blocked_domains_for_api() -> list[str]:
    """Domain-only entries, for APIs that can exclude domains server-side (Tavily)."""
    return [s for s in FACT_CHECK_BLOCKLIST if "/" not in s]


# --------------------------------------------------------------------------------------------
# Errors and context
# --------------------------------------------------------------------------------------------


class GuardError(RuntimeError):
    pass


class ToolPermissionError(GuardError):
    pass


class BudgetExceeded(GuardError):
    pass


class ToolFailed(GuardError):
    pass


@dataclass
class SearchBudget:
    """Counts searches per (claim, role, round). Shared by everyone working on one post."""

    per_agent_per_round: int
    used: Counter = field(default_factory=Counter)

    def take(self, claim_id: str, role: str, round_: int) -> int:
        key = (claim_id, role, round_)
        if self.used[key] >= self.per_agent_per_round:
            raise BudgetExceeded(
                f"{role} already used {self.used[key]} searches in round {round_}")
        self.used[key] += 1
        return self.used[key]


@dataclass
class ToolContext:
    """Who is calling and for which claim. Created by the graph, passed to every tool call."""

    run_id: str
    claim_id: str
    role: str
    round: int = 1
    claim_date: date | None = None  # pre-claim-date cutoff
    ks_claim_id: str | int | None = None  # AVeriTeC claim index (LOCAL_SEARCH only)
    tracer: Tracer | None = None
    budget: SearchBudget | None = None
    budgets: Budgets = field(default_factory=load_budgets)
    # Pages the Reader already saw for this claim. One set shared by every as_role() copy, so
    # both debaters skip pages either side has read.
    seen_urls: set[str] = field(default_factory=set)
    # The two debaters search at the same time in the graph: picking pages and marking them
    # as taken happens under this lock, so they never both read the same page.
    url_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self):
        if self.budget is None:
            self.budget = SearchBudget(self.budgets.debate.searches_per_agent_per_round)

    def as_role(self, role: str, round_: int | None = None) -> ToolContext:
        """Same post/claim/budget/tracer, different acting role (or round)."""
        return ToolContext(
            run_id=self.run_id, claim_id=self.claim_id, role=role,
            round=self.round if round_ is None else round_, claim_date=self.claim_date,
            ks_claim_id=self.ks_claim_id, tracer=self.tracer, budget=self.budget,
            budgets=self.budgets, seen_urls=self.seen_urls, url_lock=self.url_lock,
        )


# --------------------------------------------------------------------------------------------
# Backend dispatch (tests replace entries in BACKENDS with fakes)
# --------------------------------------------------------------------------------------------


# Tavily answers that mean "this key can't search right now" (bad key, rate limit, plan or
# pay-as-you-go limit used up). Retrying won't help; fall back instead.
TAVILY_UNUSABLE = {401, 403, 429, 432, 433}


def _web(query: str, ctx: ToolContext, n: int) -> list[SearchResult]:
    if backends.local_search_enabled():
        return backends.knowledge_store_search(query, ks_claim_id=ctx.ks_claim_id, max_results=n)
    try:
        return backends.tavily_search(
            query, max_results=n, end_date=ctx.claim_date,
            exclude_domains=blocked_domains_for_api(),
            timeout=ctx.budgets.tools.timeout_seconds)
    except (backends.SearchUnavailable, httpx.HTTPStatusError) as exc:
        unusable = (isinstance(exc, backends.SearchUnavailable)
                    or exc.response.status_code in TAVILY_UNUSABLE)
        if not unusable or ctx.budgets.tools.web_fallback != "wikipedia":
            raise
        # Recovery: no web search available (no key, or the free credits ran out) -> the
        # debate still gets sources from Wikipedia instead of stopping with no evidence.
        _trace(ctx, "web_search", event="fallback", status="error",
               data={"query": query, "to": "wikipedia_search", "error": repr(exc)[:200]})
        return _wiki(query, ctx, n)


def _wiki(query: str, ctx: ToolContext, n: int) -> list[SearchResult]:
    # No over-fetch: Wikipedia has no blocked/late results to filter, and each extra article
    # costs two more API requests (revision lookup + text).
    n = min(n, ctx.budgets.debate.results_per_search)
    return backends.wikipedia_search(query, max_results=n, as_of=ctx.claim_date,
                                     timeout=ctx.budgets.tools.timeout_seconds)


def _scholar(query: str, ctx: ToolContext, n: int) -> list[SearchResult]:
    return backends.scholar_search(query, max_results=n, before=ctx.claim_date,
                                   timeout=ctx.budgets.tools.timeout_seconds)


BACKENDS: dict[str, Callable[[str, ToolContext, int], list[SearchResult]]] = {
    "web_search": _web,
    "wikipedia_search": _wiki,
    "scholar_search": _scholar,
}

# Ask the backend for a few extra results so filtering still leaves `results_per_search`.
OVERFETCH = 2
# Extra results per already-read page, capped (Tavily allows at most 20 results per call).
MAX_SEEN_OVERFETCH = 10


def _check_permission(tool: str, ctx: ToolContext) -> None:
    if tool not in PERMISSIONS.get(ctx.role, frozenset()):
        _trace(ctx, tool, status="blocked", data={"reason": "permission", "role": ctx.role})
        raise ToolPermissionError(f"role {ctx.role!r} may not call {tool!r}")


def _with_retries(fn: Callable[[], object], ctx: ToolContext, tool: str):
    attempts = ctx.budgets.tools.retries + 1
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except backends.SearchUnavailable:
            raise  # config problem, retrying won't help
        except Exception as exc:  # network errors, HTTP 5xx, timeouts
            last = exc
            if attempt < attempts:
                _trace(ctx, tool, event="retry", status="error",
                       data={"attempt": attempt, "error": repr(exc)[:300]})
                time.sleep(0.5 * attempt)
    raise ToolFailed(f"{tool} failed after {attempts} attempts: {last!r}") from last


# --------------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------------


def _ls_inputs(inputs: dict) -> dict:
    ctx = inputs["ctx"]
    return {"tool": inputs["tool"], "query": inputs["query"], "role": ctx.role,
            "round": ctx.round, "claim_id": ctx.claim_id}


def _ls_outputs(results) -> dict:
    return {"results": [{"url": r.url, "title": r.title, "backend": r.backend}
                        for r in results or []]}


# LangSmith (only when LANGSMITH_TRACING=true): each search shows up as a tool run under its
# graph node. Never logs page text.
@traceable(run_type="tool", name="guarded_search", process_inputs=_ls_inputs,
           process_outputs=_ls_outputs)
def search(tool: str, query: str, ctx: ToolContext) -> list[SearchResult]:
    """Guarded search. Returns at most `results_per_search` filtered results."""
    allowed = ctx.budgets.tools.allowed_search_tools
    if tool in SEARCH_TOOLS and tool not in allowed:
        # Not an allowed tool (e.g. scored runs are web_search only): run the first allowed
        # one instead. It still uses one search from the budget.
        _trace(ctx, tool, event="rerouted", data={"query": query, "to": allowed[0]})
        tool = allowed[0]
    _check_permission(tool, ctx)
    try:
        n_used = ctx.budget.take(ctx.claim_id, ctx.role, ctx.round)
    except BudgetExceeded as exc:
        _trace(ctx, tool, event="budget_exceeded", status="blocked",
               data={"query": query, "reason": str(exc)})
        raise

    keep_n = ctx.budgets.debate.results_per_search
    start = time.perf_counter()
    try:
        n = keep_n + OVERFETCH + min(len(ctx.seen_urls), MAX_SEEN_OVERFETCH)
        raw = _with_retries(lambda: BACKENDS[tool](query, ctx, n), ctx, tool)
    except Exception as exc:
        _trace(ctx, tool, status="error", latency_start=start,
               data={"query": query, "error": repr(exc)[:300]})
        raise

    with ctx.url_lock:
        kept, dropped = filter_results(raw, ctx)
        kept = kept[:keep_n]
        ctx.seen_urls.update(r.url for r in kept)  # taken: no other search returns them
    _trace(ctx, tool, latency_start=start, data={
        "query": query,
        "backend": raw[0].backend if raw else None,
        "search_number": n_used,
        "n_raw": len(raw),
        "n_kept": len(kept),
        "dropped": dict(Counter(reason for _, reason in dropped)),
        "dropped_urls": [r.url for r, _ in dropped][:10],
        "kept_urls": [r.url for r in kept],
    })
    return kept


def filter_results(
    results: list[SearchResult], ctx: ToolContext,
) -> tuple[list[SearchResult], list[tuple[SearchResult, str]]]:
    """Leakage controls. Returns (kept, [(dropped, reason)])."""
    extra = ctx.budgets.guard.extra_blocked_sites
    policy = ctx.budgets.guard.unknown_date_policy
    kept, dropped, seen = [], [], set()
    for r in results:
        if r.url in seen:
            dropped.append((r, "duplicate"))
        elif r.url in ctx.seen_urls:
            dropped.append((r, "already_read"))
        elif is_blocked(r.url, extra):
            dropped.append((r, "fact_check_site"))
        elif ctx.claim_date and r.published_date and r.published_date > ctx.claim_date:
            dropped.append((r, "after_claim_date"))
        elif (ctx.claim_date and r.published_date is None and policy == "drop"
              and r.backend != "knowledge_store"):  # KS is pre-filtered by construction
            dropped.append((r, "undated"))
        else:
            kept.append(r)
        seen.add(r.url)
    return kept, dropped


def fill_content(result: SearchResult, ctx: ToolContext) -> SearchResult | None:
    """Make sure a result has page text, fetching it if the backend didn't return any.
    Returns None if the page can't be used (blocked after redirect, fetch failed, empty)."""
    if result.content:
        return result
    fetch_ctx = ctx.as_role("page_fetcher")
    _check_permission("fetch_page", fetch_ctx)
    start = time.perf_counter()
    try:
        final_url, title, text = _with_retries(
            lambda: backends.fetch_page(result.url, timeout=ctx.budgets.tools.timeout_seconds),
            fetch_ctx, "fetch_page")
    except Exception as exc:
        _trace(fetch_ctx, "fetch_page", status="error", latency_start=start,
               data={"url": result.url, "error": repr(exc)[:300]})
        return None
    if is_blocked(final_url, ctx.budgets.guard.extra_blocked_sites):
        _trace(fetch_ctx, "fetch_page", status="blocked", latency_start=start,
               data={"url": result.url, "final_url": final_url, "reason": "fact_check_site"})
        return None
    _trace(fetch_ctx, "fetch_page", latency_start=start,
           data={"url": result.url, "final_url": final_url, "chars": len(text)})
    if not text.strip():
        return None
    return result.model_copy(update={"url": final_url, "content": text,
                                     "title": result.title or title})


def _trace(ctx: ToolContext, tool: str, *, event: str = "tool_call", status: str = "ok",
           latency_start: float | None = None, data: dict | None = None) -> None:
    if ctx.tracer is None:
        return
    latency = (time.perf_counter() - latency_start) * 1000 if latency_start else None
    ctx.tracer.emit(TraceEvent(
        run_id=ctx.run_id, event=event, agent=ctx.role, status=status,
        latency_ms=round(latency, 1) if latency is not None else None,
        data={"tool": tool, "claim_id": ctx.claim_id, "round": ctx.round, **(data or {})},
    ))
