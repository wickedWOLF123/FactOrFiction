"""Short evidence references for the post-level agents (Main Judge, Writer).

Real evidence ids look like ev_1a2b3c4d5e, and small models garble them when copying (the
debaters' `bad_citations`). The post-level prompts show E1, E2, ... instead; code maps the
references back to real ids, so a wrong reference is dropped instead of becoming a fake id.
"""

from __future__ import annotations

import re

from src.schemas import EvidenceQuote

REF = re.compile(r"\bE(\d+)\b")


class EvidenceRefs:
    def __init__(self, evidence: list[EvidenceQuote]):
        self.evidence = list(evidence)
        self._ref = {e.evidence_id: f"E{i}" for i, e in enumerate(self.evidence, start=1)}
        self._id = {ref: eid for eid, ref in self._ref.items()}
        self.by_id = {e.evidence_id: e for e in self.evidence}

    def ref(self, evidence_id: str) -> str:
        return self._ref[evidence_id]

    def with_refs(self, text: str) -> str:
        """Real ids -> references, for text we show to the model."""
        for eid, ref in self._ref.items():
            text = text.replace(eid, ref)
        return text

    def with_ids(self, text: str) -> tuple[str, list[str]]:
        """References -> real ids, for text the model wrote. Returns (text, unknown refs);
        unknown references are left as they are so the Citation Check can see them."""
        bad: list[str] = []

        def swap(m: re.Match) -> str:
            eid = self._id.get(m.group(0))
            if eid is None:
                bad.append(m.group(0))
                return m.group(0)
            return eid

        return REF.sub(swap, text), bad

    def resolve(self, refs: list[str]) -> tuple[list[str], list[str]]:
        """A list of references (E3, [E3], or a real id) -> (real ids, unknown entries)."""
        ids, bad = [], []
        for raw in refs:
            r = raw.strip().strip("[]").strip()
            eid = self._id.get(r) or (r if r in self.by_id else None)
            if eid is None:
                if r:
                    bad.append(raw)
            elif eid not in ids:
                ids.append(eid)
        return ids, bad
