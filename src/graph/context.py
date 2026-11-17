"""Run context: the non-serializable things one post's run needs (tracer, evidence store,
budgets, per-claim tool contexts and token meters). Passed to the graph as `context=...`;
nodes read it from `runtime.context`. It never goes into graph state or checkpoints.
"""

from __future__ import annotations

import functools
import threading
import time
from dataclasses import dataclass, field

from langgraph.errors import GraphBubbleUp
from langgraph.runtime import Runtime

from src import llm
from src.config import Budgets, load_budgets
from src.schemas import Claim, TraceEvent
from src.tools import guard
from src.tools.evidence_store import EvidenceStore
from src.tracing import Tracer


@dataclass
class ClaimRun:
    """One claim's shared pieces: both debaters use the same search budget, seen-pages set
    and token meter."""

    ctx: guard.ToolContext
    meter: llm.TokenMeter
    started: float


@dataclass
class RunContext:
    run_id: str
    tracer: Tracer | None = None
    store: EvidenceStore | None = None
    budgets: Budgets = field(default_factory=load_budgets)
    model: str | None = None  # None = per-agent default (MODEL_<AGENT> or REAL_MODEL)
    meter: llm.TokenMeter = field(default_factory=llm.TokenMeter)  # whole post
    started: float = field(default_factory=time.perf_counter)
    _claims: dict[str, ClaimRun] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def claim_run(self, claim: Claim, ks_claim_id: int | None = None) -> ClaimRun:
        with self._lock:
            if claim.claim_id not in self._claims:
                self._claims[claim.claim_id] = ClaimRun(
                    ctx=guard.ToolContext(
                        run_id=self.run_id, claim_id=claim.claim_id, role="supporter",
                        claim_date=claim.claim_date, ks_claim_id=ks_claim_id,
                        tracer=self.tracer, budgets=self.budgets),
                    meter=llm.TokenMeter(parent=self.meter),
                    started=time.perf_counter())
            return self._claims[claim.claim_id]

    def emit(self, event: str, agent: str | None = None, status: str = "ok",
             latency_ms: float | None = None, **data) -> None:
        if self.tracer is not None:
            self.tracer.emit(TraceEvent(run_id=self.run_id, event=event, agent=agent,
                                        status=status, latency_ms=latency_ms, data=data))


def traced(name: str):
    """Wrap a graph node: `node_start` / `node_end` trace events with latency, and the
    claim id when the node works on one claim. Interrupts pass through untouched."""
    def wrap(fn):
        @functools.wraps(fn)
        def node(state, runtime: Runtime[RunContext]):
            rc = runtime.context
            claim = state.get("claim")
            extra = {"claim_id": claim.claim_id} if claim is not None else {}
            if state.get("side"):
                extra["side"] = state["side"]
            rc.emit("node_start", agent=name, **extra)
            start = time.perf_counter()
            try:
                out = fn(state, runtime)
            except GraphBubbleUp:
                rc.emit("node_end", agent=name, outcome="interrupt", **extra)
                raise
            except Exception as exc:
                rc.emit("node_end", agent=name, status="error", error=repr(exc)[:300],
                        latency_ms=round((time.perf_counter() - start) * 1000, 1), **extra)
                raise
            rc.emit("node_end", agent=name,
                    latency_ms=round((time.perf_counter() - start) * 1000, 1), **extra)
            return out
        return node
    return wrap
