"""Text embeddings with a disk cache (same backends as SkyDesk).

    KS_EMBEDDINGS = local   BAAI/bge-small-en-v1.5 via sentence-transformers (free, offline;
                            `uv sync --extra dense` to install). Default when installed.
                  | openai  embeddings through our Portkey client (EMBEDDING_MODEL, default
                            text-embedding-3-small; check the gateway allows it)
                  | none    no dense retrieval: BM25 only

Every vector is cached in data/index/embeddings.db (override: EMBED_CACHE), keyed by backend +
model + text hash, so a chunk is embedded at most once across all runs.
Vectors are L2-normalized; cosine similarity = dot product.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import threading
from array import array
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_MODEL = "BAAI/bge-small-en-v1.5"
# bge models retrieve better when the QUERY (not the passage) carries this instruction.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# One lock for the whole module. embed() holds it around everything that touches the model or
# the cache (including _cache() and _st_model(), which are only called from there), so with
# several worker threads only one model and one SQLite connection are ever made per process
# and cache writes never overlap.
_LOCK = threading.Lock()


def backend() -> str:
    choice = (os.getenv("KS_EMBEDDINGS") or "").strip().lower()
    if choice:
        return choice
    try:
        import sentence_transformers  # noqa: F401
        return "local"
    except ImportError:
        return "none"


def model_name(be: str) -> str:
    return LOCAL_MODEL if be == "local" else os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")


def _normalize(v: list[float]) -> list[float]:
    n = sum(x * x for x in v) ** 0.5 or 1.0
    return [x / n for x in v]


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


# ------------------------------------------------------------------------------- cache


class _Cache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, timeout=60, check_same_thread=False)
        self.conn.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec BLOB)")

    def get_many(self, keys: list[str]) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {}
        for i in range(0, len(keys), 500):
            part = keys[i:i + 500]
            rows = self.conn.execute(
                f"SELECT key, vec FROM emb WHERE key IN ({','.join('?' * len(part))})", part)
            for k, blob in rows:
                out[k] = array("f", blob).tolist()
        return out

    def put_many(self, items: dict[str, list[float]]) -> None:
        self.conn.executemany("INSERT OR REPLACE INTO emb VALUES (?, ?)",
                              [(k, array("f", v).tobytes()) for k, v in items.items()])
        self.conn.commit()


@lru_cache(maxsize=4)
def _cache(path: str) -> _Cache:  # call with _LOCK held
    return _Cache(Path(path))


def _cache_path() -> str:
    return os.getenv("EMBED_CACHE") or str(REPO_ROOT / "data" / "index" / "embeddings.db")


# ------------------------------------------------------------------------------- backends


@lru_cache(maxsize=1)
def _st_model():  # call with _LOCK held
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(LOCAL_MODEL)


def _embed_raw(texts: list[str], be: str) -> list[list[float]]:
    if be == "local":
        vecs = _st_model().encode(texts, normalize_embeddings=True, batch_size=32,
                                  show_progress_bar=False)
        return [list(map(float, v)) for v in vecs]
    if be == "openai":
        from src.llm import get_client
        out = get_client().embeddings.create(model=model_name(be), input=texts)
        return [_normalize(d.embedding) for d in out.data]
    raise ValueError(f"unknown embedding backend {be!r}")


def embed(texts: list[str], *, is_query: bool = False, be: str | None = None) -> list[list[float]]:
    """Embed texts (cached). Raises if the backend is 'none'."""
    be = be or backend()
    if be == "none":
        raise ValueError("KS_EMBEDDINGS=none: dense retrieval is off")
    if is_query and be == "local":
        texts = [BGE_QUERY_PREFIX + t for t in texts]
    tag = f"{be}:{model_name(be)}:"
    keys = [tag + hashlib.sha1(t.encode("utf-8")).hexdigest() for t in texts]
    with _LOCK:  # cache read, embedding and cache write happen one thread at a time
        cache = _cache(_cache_path())
        found = cache.get_many(list(set(keys)))
        missing = list(dict.fromkeys(
            t for t, k in zip(texts, keys, strict=True) if k not in found))
        if missing:
            new = {}
            for i in range(0, len(missing), 64):
                batch = missing[i:i + 64]
                for t, v in zip(batch, _embed_raw(batch, be), strict=True):
                    new[tag + hashlib.sha1(t.encode("utf-8")).hexdigest()] = v
            cache.put_many(new)
            found.update(new)
        return [found[k] for k in keys]
