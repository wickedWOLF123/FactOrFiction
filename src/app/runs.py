"""Background runs for the web API: each check is one `run_post()` call in its own thread.

    manager = RunManager()
    run = manager.create("The Eiffel Tower is in Berlin.")
    manager.get(run.run_id).check()         # the JSON the front end reads (CheckRun)
    manager.submit_review(run.run_id, HumanReview(action="approve"))

The pipeline itself is not changed. Two hooks watch it from outside:
  * RunTracer      every TraceEvent goes to traces/*.jsonl as usual, and to the browser
  * _WatchedGraph  same as graph.invoke(), but reports the claims as soon as they are found
                   and keeps the state, so a run paused for review can show its draft

The JSON shapes are the front end's contract: web/src/api/types.ts.
"""

from __future__ import annotations

import json
import os
import queue
import re
import threading
import time
from collections import Counter
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

from src import llm
from src.app.compare import single_agent_post
from src.config import REPO_ROOT
from src.graph.main_graph import build_graph, sorted_results
from src.graph.run import flush_langsmith, run_post
from src.schemas import Claim, HumanReview, MediaItem, Post, TraceEvent, new_id, utcnow
from src.tracing import TRACES_DIR, Tracer

RunStatus = Literal[
    "running", "needs_review", "delivered", "delivered_after_review", "rejected", "failed"]
FINISHED = {"delivered", "delivered_after_review", "rejected", "failed"}

MAX_ACTIVE = 2  # checks running at once (a check waiting for review does not count)
MAX_UNFINISHED = 10  # running + queued; more are refused

RESTARTED = "The server was restarted before this check finished. Please check it again."
NO_LLM = ("The AI service could not be reached, so nothing was checked. "
          "Check OPENAI_API_KEY, OPENAI_BASE_URL and REAL_MODEL in .env.")
NO_SEARCH = "Every search failed, so there was no evidence to check this with."
NO_BASELINE = ("The single agent could not check any claim (the AI service or every search "
               "failed).")
NO_MEDIA = ("The message has no text and none of its images or recordings could be read, so "
            "nothing was checked.")

# Trace events that mean a step failed and the pipeline carried on without it.
PROBLEMS = {
    "media_failed": "{n} image or recording(s) could not be read.",
    "claim_finder_failed": "The message could not be split into claims, so it was checked "
                           "as one.",
    "turn_failed": "{n} debate turn(s) failed.",
    "search_failed": "{n} research step(s) failed.",
    "search_skipped": "{n} search(es) failed.",
    "claim_failed": "{n} claim(s) could not be checked.",
    "fallback": "Web search was unavailable for {n} search(es); Wikipedia was used instead.",
}
# Steps that report a failed AI call as their normal event with status "error".
FALLBACKS = {
    "main_judge": "The main judge failed, so the first verdicts stand.",
    "report": "The writer failed, so the answer uses the judges' own words.",
}


class RunNotFound(KeyError):
    pass


class NotWaitingForReview(RuntimeError):
    pass


class TooManyRuns(RuntimeError):
    pass


class NothingToCompare(RuntimeError):
    """The check has no answer or no claims yet, so there is nothing to compare with."""


class BaselineBusy(RuntimeError):
    """The baseline is already running, or already done, for this check."""


class RunFailed(RuntimeError):
    """The run ended without an answer worth showing. The message is safe to show users."""


class RunTracer(Tracer):
    def __init__(self, path: Path, on_event: Callable[[TraceEvent], None]):
        super().__init__(path)
        self._on_event = on_event

    def emit(self, event: TraceEvent) -> None:
        super().emit(event)
        self._on_event(event)


class _WatchedGraph:
    """graph.invoke() with a view of what happens inside (see the module docstring)."""

    def __init__(self, graph, on_claims: Callable[[list[Claim]], None]):
        self._graph, self._on_claims = graph, on_claims
        self.state: dict = {}
        self.context = None
        self.seconds = 0.0  # time spent working, not waiting for a reviewer

    def invoke(self, payload, config, *, context):
        self.context = context
        started = time.perf_counter()
        state: dict = {}
        interrupts: list = []
        try:
            for mode, chunk in self._graph.stream(payload, config, context=context,
                                                  stream_mode=["updates", "values"]):
                if mode == "values":
                    state = chunk
                elif "__interrupt__" in chunk:
                    interrupts.extend(chunk["__interrupt__"])
                elif chunk.get("find_claims"):
                    self._on_claims(chunk["find_claims"]["claims"])
        finally:
            self.seconds += time.perf_counter() - started
        self.state = state
        return {**state, "__interrupt__": interrupts} if interrupts else state


def public_event(event: TraceEvent) -> dict:
    """A trace event for the browser. Error texts stay in the trace file: they can hold
    request details (addresses, parts of keys)."""
    out = event.model_dump(mode="json")
    data = out["data"]
    if "error" in data:
        data["error"] = _error_name(str(data["error"]))
    if str(data.get("note") or "").startswith("llm_failed"):
        data["note"] = "llm_failed"
    return out


def _error_name(text: str) -> str:
    match = re.match(r"[A-Za-z_][A-Za-z0-9_.]*", text)
    return match.group(0) if match else "error"


class Run:
    """One check. All changes go through the lock; `check()` is the JSON snapshot."""

    def __init__(self, post: Post, run_id: str | None = None):
        self.run_id = run_id or new_id("run")
        self.post = post.model_dump(mode="json")
        self.status: RunStatus = "running"
        self.created_at = utcnow().isoformat()
        self.finished_at: str | None = None
        self.claims: list[dict] = []
        self.skipped: list[str] = []
        self.result: dict | None = None
        self.review_request: dict | None = None
        self.stats: dict | None = None
        self.problems: list[str] = []
        self.error: str | None = None
        # The single-agent baseline on the same claims (started from the result page), or None
        self.baseline: dict | None = None
        self.events: list[dict] = []
        self.answer: queue.Queue[HumanReview] = queue.Queue(maxsize=1)
        self.lock = threading.RLock()

    # ------------------------------------------------------------------ views

    def check(self) -> dict:
        with self.lock:
            return {
                "id": self.run_id, "post": self.post, "status": self.status,
                "created_at": self.created_at, "finished_at": self.finished_at,
                "claims": self.claims, "result": self.result,
                "review_request": self.review_request, "stats": self.stats,
                "problems": self.problems, "error": self.error,
                "baseline": self.baseline,
            }

    def summary(self) -> dict:
        with self.lock:
            return {
                "id": self.run_id, "post": self.post, "status": self.status,
                "created_at": self.created_at, "finished_at": self.finished_at,
                "n_claims": len(self.claims), "error": self.error,
                "overall_label": self.result["report"]["overall_label"]
                if self.result else None,
                "reasons": self.review_request["reasons"] if self.review_request else [],
            }

    def events_from(self, start: int) -> tuple[list[tuple[int, dict]], bool]:
        """Events with index >= start, and whether more may come. Old `run_status` events
        (a run that was paused and went on) are left out: the stream ends at the first one."""
        with self.lock:
            live = self.status == "running"
            if start > len(self.events):
                start = 0  # the server was restarted: this client saw an older list
            last = len(self.events) - 1
            found = [(i, e) for i, e in enumerate(self.events[start:], start)
                     if e["event"] != "run_status" or (not live and i == last)]
            return found, live

    # ------------------------------------------------------------------ changes

    def add_event(self, event: TraceEvent) -> None:
        with self.lock:
            if event.event == "claims_found":
                self.skipped = list(event.data.get("skipped") or [])
            self.events.append(public_event(event))

    def add_api_event(self, name: str, **data: Any) -> None:
        self.add_event(TraceEvent(run_id=self.run_id, event=name, agent="api", data=data))

    def set_claims(self, claims: list[Claim]) -> None:
        with self.lock:
            self.claims = [c.model_dump(mode="json") for c in claims]
            self.add_api_event("claims", claims=self.claims)

    def set_status(self, status: RunStatus) -> None:
        with self.lock:
            self.status = status
            if status in FINISHED:
                self.finished_at = utcnow().isoformat()
            if status != "running":
                self.add_api_event("run_status", status=status)

    # ------------------------------------------------------------------ disk

    def to_record(self) -> dict:
        with self.lock:
            return {**self.check(), "skipped": self.skipped, "events": self.events}

    @classmethod
    def from_record(cls, record: dict) -> Run:
        run = cls(Post.model_validate(record["post"]), run_id=record["id"])
        for name in ("status", "created_at", "finished_at", "claims", "skipped", "result",
                     "review_request", "stats", "problems", "error", "events"):
            setattr(run, name, record[name])
        run.baseline = record.get("baseline")  # missing in checks saved before the compare view
        if run.baseline and run.baseline["status"] == "running":
            run.baseline = {**run.baseline, "status": "failed", "error": RESTARTED}
        if run.status not in FINISHED:  # its thread and checkpoint are gone
            run.error, run.review_request = RESTARTED, None
            run.set_status("failed")
        return run


class RunManager:
    def __init__(self, folder: Path | str | None = None,
                 graph_factory: Callable[[], Any] = build_graph,
                 uploads: Path | str | None = None):
        self.folder = Path(folder or os.getenv("WEB_RUNS_DIR") or REPO_ROOT / "data" / "web_runs")
        # Uploaded files: <uploads>/<run_id>/<generated name> (data/web_uploads by default)
        self.uploads = Path(uploads or os.getenv("WEB_UPLOADS_DIR")
                            or self.folder.parent / "web_uploads")
        self._graph_factory = graph_factory
        self._slots = threading.BoundedSemaphore(MAX_ACTIVE)
        self._lock = threading.Lock()
        self._runs: dict[str, Run] = {}
        self._load()

    # ------------------------------------------------------------------ API

    def create(self, text: str, claim_date: date | None = None,
               media: list[MediaItem] | None = None, run_id: str | None = None) -> Run:
        """`media` files must already be stored under `upload_dir(run_id)`."""
        run = Run(Post(text=text, claim_date=claim_date, media=media or []), run_id=run_id)
        with self._lock:
            if sum(r.status == "running" for r in self._runs.values()) >= MAX_UNFINISHED:
                raise TooManyRuns
            self._runs[run.run_id] = run
        self._save(run)
        threading.Thread(target=self._work, args=(run,), name=run.run_id, daemon=True).start()
        return run

    def upload_dir(self, run_id: str) -> Path:
        return self.uploads / run_id

    def get(self, run_id: str) -> Run:
        with self._lock:
            if run_id not in self._runs:
                raise RunNotFound(run_id)
            return self._runs[run_id]

    def list(self) -> list[Run]:
        with self._lock:
            return sorted(self._runs.values(), key=lambda r: r.created_at, reverse=True)

    def submit_review(self, run_id: str, review: HumanReview) -> Run:
        run = self.get(run_id)
        with run.lock:  # a second reviewer pressing the button gets NotWaitingForReview
            if run.status != "needs_review":
                raise NotWaitingForReview(run_id)
            run.review_request = None
            run.set_status("running")
            run.answer.put_nowait(review)
        return run

    def start_baseline(self, run_id: str) -> Run:
        """Run the single-agent baseline on the claims of a check that has its answer."""
        run = self.get(run_id)
        with run.lock:
            if not run.result or not run.claims:
                raise NothingToCompare(run_id)
            if run.baseline and run.baseline["status"] != "failed":
                raise BaselineBusy(run_id)
            run.baseline = {"status": "running", "started_at": utcnow().isoformat(),
                            "finished_at": None, "overall_label": None, "claims": [],
                            "stats": None, "error": None}
        self._save(run)
        threading.Thread(target=self._work_baseline, args=(run,),
                         name=f"{run.run_id}-single", daemon=True).start()
        return run

    # ------------------------------------------------------------------ the worker thread

    def _work_baseline(self, run: Run) -> None:
        self._slots.acquire()
        try:
            with run.lock:
                post = Post.model_validate(run.post)
                claims = [Claim.model_validate(c) for c in run.claims]
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            tracer = Tracer(TRACES_DIR / f"{stamp}_web_{run.run_id}_single.jsonl")
            out = single_agent_post(claims, post.media, run_id=f"{run.run_id}-single",
                                    tracer=tracer)
            nothing = all(c["error"] and not c["evidence"] for c in out["claims"])
            done = {"status": "failed", "error": NO_BASELINE} if nothing else \
                {**out, "status": "done", "error": None}
        except Exception as exc:  # the baseline must never stay "running" forever
            print(f"[web] {run.run_id} baseline failed: {exc!r}")  # details: server log only
            done = {"status": "failed", "error": "The single agent stopped because of an "
                                                 f"unexpected error ({type(exc).__name__})."}
        finally:
            self._slots.release()
        with run.lock:
            run.baseline = {**(run.baseline or {}), **done, "finished_at": utcnow().isoformat()}
        self._save(run)
        flush_langsmith()

    def _work(self, run: Run) -> None:
        graph = None
        self._slots.acquire()
        try:
            graph = _WatchedGraph(self._graph_factory(), run.set_claims)

            def ask_reviewer(request: dict) -> dict:
                self._check_it_worked(run)
                self._store_result(run, graph)
                with run.lock:
                    run.review_request = {k: v for k, v in request.items()
                                          if k != "how_to_resume"}
                    run.set_status("needs_review")
                self._save(run)
                self._slots.release()  # let another check run while a person decides
                try:
                    return run.answer.get().model_dump()
                finally:
                    self._slots.acquire()

            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            tracer = RunTracer(TRACES_DIR / f"{stamp}_web_{run.run_id}.jsonl", run.add_event)
            out = run_post(Post.model_validate(run.post), review=ask_reviewer,
                           name=run.run_id, tracer=tracer, graph=graph)
            self._check_it_worked(run)
            self._store_result(run, graph)
            run.set_status(out.state["status"])
        except Exception as exc:  # the run must never stay "running" forever
            with run.lock:
                run.error = str(exc) if isinstance(exc, RunFailed) else \
                    f"The check stopped because of an unexpected error ({type(exc).__name__})."
                run.result, run.review_request = None, None
                run.set_status("failed")
            if not isinstance(exc, RunFailed):
                print(f"[web] {run.run_id} failed: {exc!r}")  # details: server log only
        finally:
            self._slots.release()
            self._save(run)
            flush_langsmith()

    @staticmethod
    def _check_it_worked(run: Run) -> None:
        """The pipeline turns outages into "Couldn't verify". That is right for one failed
        step, but with no AI call or no search at all nothing was checked: say so instead."""
        with run.lock:
            unreadable = any(e["event"] == "media_unreadable" for e in run.events)
            calls = [e["status"] for e in run.events if e["event"] == "llm_call"]
            searches = [e["status"] for e in run.events
                        if e["event"] == "tool_call" and "query" in e["data"]]
        if unreadable:  # no text and no media item could be read: not an "Opinion"
            raise RunFailed(NO_MEDIA)
        if "ok" not in calls:
            raise RunFailed(NO_LLM)
        if searches and "ok" not in searches:
            raise RunFailed(NO_SEARCH)

    @staticmethod
    def _store_result(run: Run, graph: _WatchedGraph) -> None:
        state = graph.state
        review = state.get("review")
        meter = graph.context.meter
        with run.lock:
            searches = [e for e in run.events
                        if e["event"] == "tool_call" and "query" in e["data"]]
            counts = Counter(e["event"] for e in run.events)
            # The gate's decision BEFORE any human review (after an edit the graph's own
            # value says "deliver", because a reviewer signed off).
            gate = run.result["gate"] if run.result else state["gate"].model_dump(mode="json")
            run.result = {
                "media_notes": [n.model_dump(mode="json")
                                for n in state.get("media_notes") or []],
                "claims": [c.model_dump(mode="json") for c in state["claims"]],
                "skipped": run.skipped,
                "claim_results": [r.model_dump(mode="json") for r in sorted_results(state)],
                "verdict": state["verdict"].model_dump(mode="json"),
                "report": state["report"].model_dump(mode="json"),
                "citations": state["citations"].model_dump(mode="json"),
                "gate": gate,
                "review": review.model_dump(mode="json") if review else None,
            }
            run.stats = {
                "seconds": round(graph.seconds, 1), "tokens": meter.total,
                "input_tokens": meter.input_tokens, "output_tokens": meter.output_tokens,
                "llm_calls": meter.calls, "searches": len(searches),
                "search_backends": sorted({e["data"]["backend"] for e in searches
                                           if e["data"].get("backend")}),
                "model": llm.default_model(),
            }
            failed = {e["event"] for e in run.events if e["status"] == "error"}
            run.problems = [text.format(n=counts[name]) for name, text in PROBLEMS.items()
                            if counts[name]]
            run.problems += [text for name, text in FALLBACKS.items() if name in failed]

    # ------------------------------------------------------------------ disk

    def _save(self, run: Run) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{run.run_id}.json"
        with run.lock:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(run.to_record(), ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)

    def _load(self) -> None:
        for path in sorted(self.folder.glob("run_*.json")):
            try:
                run = Run.from_record(json.loads(path.read_text(encoding="utf-8")))
            except (ValueError, KeyError) as exc:
                print(f"[web] skipped unreadable run file {path.name}: {exc!r}")
                continue
            self._runs[run.run_id] = run
