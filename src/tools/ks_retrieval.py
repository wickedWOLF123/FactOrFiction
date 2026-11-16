"""Two-stage search over one claim's AVeriTeC knowledge store (LOCAL_SEARCH=true).

A claim's store holds up to ~1,000 scraped pages, each just a flat list of sentences (no
headings or sections survive scraping), so:

  Stage 1  BM25 over whole pages (cheap, no embeddings)  -> top PAGE_POOL pages
  Stage 2  chunk those pages into windows of WINDOW consecutive sentences (step STRIDE, so
           neighbouring windows overlap by one sentence), then SkyDesk-style hybrid ranking:
           BM25 over all windows + dense (embeddings) over the best DENSE_POOL windows,
           fused with reciprocal rank fusion (RRF, k=60).
  Output   group the top windows by page -> one SearchResult per page whose `content` is that
           page's best windows (overlaps merged, gaps marked "[...]"), so the Evidence Reader
           sees exact sentences it can quote.

Why sentence windows instead of SkyDesk's structure-aware chunks: there is no structure left
to split on, and useful evidence is usually 1-3 sentences. Why only embed stage-2 windows:
embedding every sentence of every page would be millions of tokens per claim.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlsplit

from src.schemas import SearchResult
from src.tools import embeddings
from src.tools.text import BM25, tokenize

PAGE_POOL = 30        # pages kept after stage 1
WINDOW = 3            # sentences per chunk
STRIDE = 2            # step between chunk starts (overlap = WINDOW - STRIDE)
MAX_SENTS_PER_PAGE = 400  # very long scraped pages are cut (boilerplate tails)
DENSE_POOL = 200      # windows (best by BM25) that get embedded and dense-ranked
RANK_POOL = 30        # ranks beyond this don't count in RRF
RRF_K = 60
WINDOWS_PER_PAGE = 3  # best windows shown to the Reader per page

Embedder = Callable[[list[str], bool], list[list[float]]]  # (texts, is_query) -> vectors


@dataclass
class Window:
    page: int        # index into the page list
    start: int       # first sentence index
    end: int         # one past the last sentence index
    text: str


def make_windows(sents: list[str], page: int) -> list[Window]:
    sents = sents[:MAX_SENTS_PER_PAGE]
    if not sents:
        return []
    starts = list(range(0, max(1, len(sents) - WINDOW + 1), STRIDE))
    if starts[-1] + WINDOW < len(sents):  # make sure the tail is covered
        starts.append(len(sents) - WINDOW)
    return [Window(page, s, min(s + WINDOW, len(sents)), " ".join(sents[s:s + WINDOW]))
            for s in starts]


def _default_embedder() -> Embedder | None:
    if embeddings.backend() == "none":
        return None
    return lambda texts, is_query: embeddings.embed(texts, is_query=is_query)


def _embed_text(w: Window, url: str) -> str:
    """Like SkyDesk's embed_text (heading + body): prefix the site so a window that says
    'the company denied it' still carries where it came from."""
    host = (urlsplit(url).hostname or "").removeprefix("www.")
    return f"{host}: {w.text}"


def search_pages(
    query: str,
    pages: list[tuple[str, list[str]]],
    *,
    max_results: int,
    embedder: Embedder | None | str = "default",
) -> list[SearchResult]:
    """`pages` = [(url, sentences)] for one claim. Returns up to max_results pages."""
    if not pages:
        return []
    q = tokenize(query)
    if not q:
        return []

    # ---- stage 1: BM25 over whole pages
    page_scores = BM25([tokenize(" ".join(s[:MAX_SENTS_PER_PAGE])) for _, s in pages]).scores(q)
    top_pages = [i for i in sorted(range(len(pages)), key=lambda i: -page_scores[i])
                 if page_scores[i] > 0][:PAGE_POOL]
    if not top_pages:
        return []

    # ---- stage 2: sentence windows, hybrid ranking
    windows = [w for i in top_pages for w in make_windows(pages[i][1], i)]
    bm = BM25([tokenize(_embed_text(w, pages[w.page][0])) for w in windows]).scores(q)
    bm_order = [i for i in sorted(range(len(windows)), key=lambda i: -bm[i]) if bm[i] > 0]
    ranks: dict[int, dict[str, int]] = {}
    for r, i in enumerate(bm_order[:RANK_POOL]):
        ranks.setdefault(i, {})["bm25"] = r

    if embedder == "default":
        embedder = _default_embedder()
    if embedder is not None and bm_order:
        cand = bm_order[:DENSE_POOL]
        vecs = embedder([_embed_text(windows[i], pages[windows[i].page][0]) for i in cand], False)
        qv = embedder([query], True)[0]
        sims = [embeddings.dot(qv, v) for v in vecs]
        dn_order = [cand[j] for j in sorted(range(len(cand)), key=lambda j: -sims[j])]
        for r, i in enumerate(dn_order[:RANK_POOL]):
            ranks.setdefault(i, {})["dense"] = r

    fused = sorted(ranks, key=lambda i: -sum(1.0 / (RRF_K + 1 + v) for v in ranks[i].values()))

    # ---- group by page, best pages first
    by_page: dict[int, list[Window]] = {}
    for i in fused:
        w = windows[i]
        if w.page not in by_page and len(by_page) >= max_results:
            continue
        group = by_page.setdefault(w.page, [])
        if len(group) < WINDOWS_PER_PAGE:
            group.append(w)

    results = []
    for rank, (page_i, wins) in enumerate(by_page.items()):
        url, sents = pages[page_i]
        results.append(SearchResult(
            url=url, title=sents[0][:120], content=_merge(wins, sents),
            source_tool="web_search", backend="knowledge_store", query=query, rank=rank,
        ))
    return results


def _merge(wins: list[Window], sents: list[str]) -> str:
    """Merge overlapping windows into spans of exact sentences, in page order."""
    spans: list[list[int]] = []
    for w in sorted(wins, key=lambda w: w.start):
        if spans and w.start <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], w.end)
        else:
            spans.append([w.start, w.end])
    return "\n[...]\n".join(" ".join(sents[a:b]) for a, b in spans)
