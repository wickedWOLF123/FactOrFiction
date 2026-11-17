"""Run one post through the main graph (used by the scripts and, later, the web app).

    result = run_post(post)                       # auto-approves if the gate asks for review
    result = run_post(post, review=ask_on_stdin)  # or any function: payload -> resume dict
    result.state["report"].plain_answer
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from langgraph.types import Command

from src import llm
from src.graph.context import RunContext
from src.graph.main_graph import build_graph
from src.schemas import Post
from src.tools.evidence_store import EvidenceStore
from src.tracing import Tracer

Reviewer = Callable[[dict], dict]


def auto_approve(payload: dict) -> dict:
    return {"action": "approve", "reviewer": "auto", "note": "auto-approved (no human)"}


@dataclass
class RunResult:
    state: dict
    context: RunContext
    seconds: float
    review_requests: list[dict] = field(default_factory=list)  # interrupt payloads, in order

    @property
    def trace_path(self):
        return self.context.tracer.path if self.context.tracer else None


def run_post(
    post: Post,
    *,
    ks_sources: list[tuple[str, int]] | None = None,
    review: Reviewer = auto_approve,
    name: str | None = None,
    tracer: Tracer | None = None,
    store: EvidenceStore | None = None,
    graph=None,
) -> RunResult:
    name = name or post.post_id
    tracer = tracer or Tracer.new(f"graph_{name}")
    rc = RunContext(run_id=name, tracer=tracer, store=store or EvidenceStore())
    graph = graph or build_graph()
    config = {
        "configurable": {"thread_id": f"{name}-{int(time.time())}"},
        # LangSmith only (ignored when LANGSMITH_TRACING is off):
        "run_name": f"post:{name}",
        "tags": ["isthisreal", post.source,
                 "local_search" if os.getenv("LOCAL_SEARCH", "").lower() == "true"
                 else "online_search"],
        "metadata": {"post_id": post.post_id, "model": llm.default_model(),
                     "trace_file": tracer.path.name},
    }
    start = time.perf_counter()
    payload: dict | Command = {"post": post}
    if ks_sources:
        payload["ks_sources"] = ks_sources
    requests = []
    while True:
        state = graph.invoke(payload, config, context=rc)
        waiting = state.get("__interrupt__")
        if not waiting:
            break
        request = waiting[0].value
        requests.append(request)
        rc.emit("interrupt", agent="human_review", reasons=request["reasons"])
        payload = Command(resume=review(request))
    return RunResult(state=state, context=rc, seconds=time.perf_counter() - start,
                     review_requests=requests)


def flush_langsmith() -> None:
    """Send any queued LangSmith runs before the process exits."""
    if llm.langsmith_enabled():
        from langchain_core.tracers.langchain import wait_for_all_tracers

        wait_for_all_tracers()
