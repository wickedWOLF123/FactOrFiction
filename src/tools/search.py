"""Search backends. Raw API access only: NO permission/budget/date/blocklist logic here.
Agents never call these directly; they go through `src.tools.guard`.

    web_search        LOCAL_SEARCH=true  -> two-stage search, claim's AVeriTeC knowledge store
                      LOCAL_SEARCH=false -> Tavily
    wikipedia_search  MediaWiki API, article text as of the claim date (always live, free)
    scholar_search    Semantic Scholar paper search, abstracts (always live, free)

Each backend returns list[SearchResult], with `content` filled when the backend gives text.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path

import httpx

from src.schemas import SearchResult
from src.tools.text import html_to_text

USER_AGENT = "IsThisReal/0.1 (INF 385T student project; github.com/wickedWOLF123/IsThisReal)"
REPO_ROOT = Path(__file__).resolve().parents[2]


class SearchUnavailable(RuntimeError):
    """The backend can't serve this request (missing key, missing knowledge-store file...)."""


def local_search_enabled() -> bool:
    return os.getenv("LOCAL_SEARCH", "false").strip().lower() in {"1", "true", "yes"}


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%SZ", "%a, %d %b %Y %H:%M:%S %Z", "%d-%m-%Y"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date()
    except ValueError:
        return None


# --------------------------------------------------------------------------------------------
# Web: Tavily
# --------------------------------------------------------------------------------------------


def tavily_search(
    query: str,
    *,
    max_results: int,
    end_date: date | None,
    exclude_domains: list[str],
    timeout: float,
) -> list[SearchResult]:
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        raise SearchUnavailable("TAVILY_API_KEY is not set (or set LOCAL_SEARCH=true)")
    body = {
        "query": query,
        "max_results": max_results,
        "search_depth": "basic",  # 1 credit
        "include_raw_content": "text",
        "include_published_date": True,
        "exclude_domains": exclude_domains[:150],
    }
    if end_date:
        body["end_date"] = end_date.isoformat()
    r = httpx.post("https://api.tavily.com/search", json=body, timeout=timeout,
                   headers={"Authorization": f"Bearer {key}"})
    r.raise_for_status()
    return [
        SearchResult(
            url=item["url"], title=item.get("title") or "", snippet=item.get("content") or "",
            content=item.get("raw_content") or None,
            published_date=_parse_date(item.get("published_date")),
            source_tool="web_search", backend="tavily", query=query, rank=i,
        )
        for i, item in enumerate(r.json().get("results", []))
    ]


# --------------------------------------------------------------------------------------------
# Web (local): AVeriTeC knowledge store
# --------------------------------------------------------------------------------------------
# Layout (from the AVeriTeC baseline code): <AVERITEC_KS_DIR>/<claim index>.json, one JSON object
# per line, each a scraped page: {"url": ..., "url2text": [sentence, ...], ...}.
# Every page was retrieved with a date cutoff before the claim date, so no date filter is needed.


def ks_dir() -> Path:
    return Path(os.getenv("AVERITEC_KS_DIR") or REPO_ROOT / "data" / "averitec" / "knowledge_store")


@lru_cache(maxsize=64)
def _load_ks(path: str) -> list[tuple[str, list[str]]]:
    docs: dict[str, list[str]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            url, sents = row.get("url"), row.get("url2text") or []
            if url and sents and url not in docs:  # same URL can appear for several queries
                docs[url] = [s.strip() for s in sents if s and s.strip()]
    return list(docs.items())


def knowledge_store_search(
    query: str, *, ks_claim_id: str | int | None, max_results: int,
) -> list[SearchResult]:
    """Two-stage search (BM25 pages -> sentence windows -> hybrid). See ks_retrieval.py."""
    if ks_claim_id is None:
        raise SearchUnavailable("LOCAL_SEARCH needs an AVeriTeC claim index (ctx.ks_claim_id)")
    path = ks_dir() / f"{ks_claim_id}.json"
    if not path.exists():
        raise SearchUnavailable(f"knowledge store file not found: {path}")
    from src.tools.ks_retrieval import search_pages  # local import: avoids a cycle
    return search_pages(query, _load_ks(str(path)), max_results=max_results)


# --------------------------------------------------------------------------------------------
# Wikipedia: article text as it was on the claim date (avoids leakage from later edits)
# --------------------------------------------------------------------------------------------

WIKI_API = "https://en.wikipedia.org/w/api.php"


class _Throttle:
    """Process-wide minimum gap between calls (thread-safe). Parallel debate teams share
    each API (Wikipedia, Semantic Scholar: our S2 key allows 1 request/s), so every call
    waits its turn here."""

    def __init__(self, min_interval: float):
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._last = 0.0

    def wait(self) -> None:
        with self._lock:
            delay = self._last + self.min_interval - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self._last = time.monotonic()


WIKI_THROTTLE = _Throttle(min_interval=0.3)


def _wiki_get(params: dict, timeout: float) -> dict:
    # One search is several requests (search + one or two per article), and parallel debate
    # teams share the API: without spacing, Wikipedia answers 429 Too Many Requests.
    params = {**params, "format": "json", "formatversion": 2}
    headers = {"User-Agent": USER_AGENT}
    for attempt in range(3):
        WIKI_THROTTLE.wait()
        r = httpx.get(WIKI_API, params=params, headers=headers, timeout=timeout)
        if r.status_code != 429:
            break
        time.sleep(float(r.headers.get("retry-after") or 2 * (attempt + 1)))
    r.raise_for_status()
    return r.json()


def wikipedia_search(
    query: str, *, max_results: int, as_of: date | None, timeout: float,
) -> list[SearchResult]:
    hits = _wiki_get({"action": "query", "list": "search", "srsearch": query,
                      "srlimit": max_results}, timeout)["query"]["search"]
    results = []
    for rank, hit in enumerate(hits):
        title = hit["title"]
        if as_of:
            pages = _wiki_get({"action": "query", "prop": "revisions", "titles": title,
                               "rvlimit": 1, "rvdir": "older", "rvprop": "ids|timestamp",
                               "rvstart": f"{as_of.isoformat()}T00:00:00Z"}, timeout)
            revs = pages["query"]["pages"][0].get("revisions")
            if not revs:  # article did not exist yet on the claim date
                continue
            revid, rev_date = revs[0]["revid"], _parse_date(revs[0]["timestamp"])
            parsed = _wiki_get({"action": "parse", "oldid": revid, "prop": "text"}, timeout)
            url = f"https://en.wikipedia.org/w/index.php?oldid={revid}"
        else:
            parsed = _wiki_get({"action": "parse", "page": title, "prop": "text"}, timeout)
            rev_date = _parse_date(hit.get("timestamp"))
            url = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
        _, text = html_to_text(parsed["parse"]["text"])
        results.append(SearchResult(
            url=url, title=title, content=text, published_date=rev_date,
            source_tool="wikipedia_search", backend="wikipedia", query=query, rank=rank,
        ))
    return results


# --------------------------------------------------------------------------------------------
# Semantic Scholar: papers published before the claim date, abstract as content
# --------------------------------------------------------------------------------------------


S2_THROTTLE = _Throttle(min_interval=1.1)  # key limit is 1 RPS; small safety margin


def scholar_search(
    query: str, *, max_results: int, before: date | None, timeout: float,
) -> list[SearchResult]:
    params = {"query": query, "limit": max_results,
              "fields": "title,url,abstract,publicationDate,year,venue"}
    if before:
        params["publicationDateOrYear"] = f":{before.isoformat()}"
    headers = {"User-Agent": USER_AGENT}
    if os.getenv("SEMANTIC_SCHOLAR_API_KEY"):
        headers["x-api-key"] = os.environ["SEMANTIC_SCHOLAR_API_KEY"]
    S2_THROTTLE.wait()
    r = httpx.get("https://api.semanticscholar.org/graph/v1/paper/search",
                  params=params, headers=headers, timeout=timeout)
    if r.status_code == 429:  # one polite second try; the guard's retry handles the rest
        time.sleep(2.0)
        S2_THROTTLE.wait()
        r = httpx.get("https://api.semanticscholar.org/graph/v1/paper/search",
                      params=params, headers=headers, timeout=timeout)
    r.raise_for_status()
    results = []
    for rank, p in enumerate(r.json().get("data") or []):
        if not p.get("abstract"):
            continue
        pub = _parse_date(p.get("publicationDate")) or (
            date(p["year"], 1, 1) if p.get("year") else None)
        results.append(SearchResult(
            url=p.get("url") or f"https://www.semanticscholar.org/paper/{p['paperId']}",
            title=p.get("title") or "", content=p["abstract"], published_date=pub,
            snippet=p.get("venue") or "", source_tool="scholar_search",
            backend="semantic_scholar", query=query, rank=rank,
        ))
    return results


# --------------------------------------------------------------------------------------------
# Page fetch (only for results that came back without text)
# --------------------------------------------------------------------------------------------


def fetch_page(url: str, *, timeout: float) -> tuple[str, str, str]:
    """Return (final_url, title, text)."""
    r = httpx.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout,
                  follow_redirects=True)
    r.raise_for_status()
    if "html" not in r.headers.get("content-type", "html"):
        raise SearchUnavailable(f"not an HTML page: {r.headers.get('content-type')}")
    title, text = html_to_text(r.text)
    return str(r.url), title, text
