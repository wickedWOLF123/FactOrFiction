"""Cross-run evidence store (SQLite, standard library).

Every EvidenceQuote the Evidence Reader produces is saved here with its permanent evidence_id,
so later runs (e.g. the Report agent, or a repeat of the same claim) can look citations up
instead of searching again. File: data/evidence.db (gitignored; override with EVIDENCE_DB).

    store = EvidenceStore()
    store.add(evidence)
    store.get(["ev_ab12..."])
    store.for_claim("Narendra Modi confirmed that Tesla ...")
    store.search("tesla free car", limit=10)
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

from src.schemas import EvidenceQuote
from src.tools.text import normalize_ws

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "evidence.db"


def default_path() -> Path:
    """data/evidence.db, or the EVIDENCE_DB env var if set."""
    return Path(os.getenv("EVIDENCE_DB") or DEFAULT_PATH)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS evidence (
    evidence_id  TEXT PRIMARY KEY,
    claim_id     TEXT NOT NULL,
    claim_key    TEXT NOT NULL,   -- normalized claim text, for cross-run lookup
    url          TEXT NOT NULL,
    stance       TEXT NOT NULL,
    found_by     TEXT NOT NULL,
    run_id       TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    record       TEXT NOT NULL    -- full EvidenceQuote JSON
);
CREATE INDEX IF NOT EXISTS idx_evidence_claim_key ON evidence(claim_key);
CREATE INDEX IF NOT EXISTS idx_evidence_url ON evidence(url);
"""


class EvidenceStore:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else default_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def add(self, items: list[EvidenceQuote]) -> int:
        rows = [(e.evidence_id, e.claim_id, normalize_ws(e.claim_text), e.url, e.stance,
                 e.found_by, e.run_id, e.created_at.isoformat(), e.model_dump_json())
                for e in items]
        with self._conn() as c:
            cur = c.executemany(
                "INSERT OR IGNORE INTO evidence VALUES (?,?,?,?,?,?,?,?,?)", rows)
            return cur.rowcount

    def get(self, evidence_ids: list[str]) -> list[EvidenceQuote]:
        if not evidence_ids:
            return []
        marks = ",".join("?" * len(evidence_ids))
        with self._conn() as c:
            rows = c.execute(f"SELECT record FROM evidence WHERE evidence_id IN ({marks})",
                             evidence_ids).fetchall()
        return [EvidenceQuote.model_validate(json.loads(r[0])) for r in rows]

    def for_claim(self, claim_text: str) -> list[EvidenceQuote]:
        """All evidence ever saved for this exact claim wording (any run)."""
        with self._conn() as c:
            rows = c.execute("SELECT record FROM evidence WHERE claim_key = ? ORDER BY created_at",
                             (normalize_ws(claim_text),)).fetchall()
        return [EvidenceQuote.model_validate(json.loads(r[0])) for r in rows]

    def search(self, text: str, limit: int = 20) -> list[EvidenceQuote]:
        """Simple keyword lookup over claim text and quotes (all words must appear)."""
        words = [w for w in normalize_ws(text).split() if len(w) > 2][:8]
        if not words:
            return []
        where = " AND ".join("(claim_key LIKE ? OR lower(record) LIKE ?)" for _ in words)
        params = [p for w in words for p in (f"%{w}%", f"%{w}%")]
        with self._conn() as c:
            rows = c.execute(f"SELECT record FROM evidence WHERE {where} "
                             f"ORDER BY created_at DESC LIMIT ?", (*params, limit)).fetchall()
        return [EvidenceQuote.model_validate(json.loads(r[0])) for r in rows]
