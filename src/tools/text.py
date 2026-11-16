"""Small text helpers: HTML -> plain text, tokenizing, BM25, whitespace normalizing.
Standard library only."""

from __future__ import annotations

import math
import re
from collections import Counter
from html.parser import HTMLParser

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an and are as at be been but by for from has have he her his i in is it its of on or "
    "she that the their they this to was were will with you your".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _WORD.findall(text.lower()) if t not in _STOP]


def normalize_ws(text: str) -> str:
    """Lowercase, unify quotes/dashes, collapse whitespace: used for verbatim quote checks."""
    text = (text.replace("’", "'").replace("‘", "'").replace("“", '"')
            .replace("”", '"').replace("–", "-").replace("—", "-"))
    return re.sub(r"\s+", " ", text).strip().lower()


class BM25:
    """Okapi BM25 over a list of documents (each a list of tokens)."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = (sum(self.len) / len(docs)) if docs else 0.0
        df: Counter[str] = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, dl in zip(self.tf, self.len, strict=True):
            s = 0.0
            for t in query:
                if t not in tf:
                    continue
                f = tf[t]
                s += self.idf[t] * f * (self.k1 + 1) / (
                    f + self.k1 * (1 - self.b + self.b * dl / (self.avg or 1)))
            out.append(s)
        return out


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def relevant_excerpt(text: str, query: str, max_chars: int, gap: str = "\n[...]\n") -> str:
    """Pick the sentences most relevant to `query` (BM25), keep them in original order, and
    join non-adjacent runs with `gap`, up to `max_chars`. Short texts are returned as is.

    Quotes stay verbatim-checkable: every kept sentence is exact source text, and the gap
    marker stops a "quote" from silently spanning two distant passages."""
    if len(text) <= max_chars:
        return text
    sents = [s.strip() for s in _SENT_SPLIT.split(text) if s and s.strip()]
    if not sents:
        return text[:max_chars]
    scores = BM25([tokenize(s) for s in sents]).scores(tokenize(query))
    chosen: set[int] = set()
    used = 0
    for i in sorted(range(len(sents)), key=lambda i: scores[i], reverse=True):
        if scores[i] <= 0:
            break
        # take the sentence plus one neighbour on each side for context
        for j in (i - 1, i, i + 1):
            if 0 <= j < len(sents) and j not in chosen and used + len(sents[j]) < max_chars:
                chosen.add(j)
                used += len(sents[j]) + 1
        if used >= max_chars * 0.9:
            break
    if not chosen:
        return text[:max_chars]
    out, prev = [], None
    for j in sorted(chosen):
        if prev is not None and j != prev + 1:
            out.append(gap)
        elif prev is not None:
            out.append(" ")
        out.append(sents[j])
        prev = j
    return "".join(out)


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript", "head", "nav", "footer", "header", "form", "svg"}
    _BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr", "section", "article"}

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.skip = 0
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self.skip += 1
        if tag == "title":
            self._in_title = True
        if tag in self._BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self._SKIP and self.skip:
            self.skip -= 1
        if tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self.skip:
            self.parts.append(data)


def html_to_text(html: str) -> tuple[str, str]:
    """Return (title, text). Good enough for news pages and Wikipedia HTML."""
    p = _TextExtractor()
    p.feed(html)
    text = "".join(p.parts)
    text = re.sub(r"\[\d+\]", "", text)  # Wikipedia footnote markers
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    return p.title.strip(), "\n".join(ln for ln in lines if ln)
