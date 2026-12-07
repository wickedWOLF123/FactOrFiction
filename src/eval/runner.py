"""Scored-run runner: one system, one AVeriTeC claim -> one ResultRecord.

    uv run python -m src.eval.runner --system single --slice all --run-name pilot --limit 5
    uv run python -m src.eval.runner --system full --slice repeat50 --repeat 3 --run-name main

Systems: full (our whole pipeline), single (one agent), majority (3 single agents vote),
no_skeptic (our system without the Skeptic), single_forced (the single agent made to use its
whole search budget: run_single_agent(..., force_budget=True)). Every run:
  * uses the claim exactly as given (the Claim Finder is skipped) and never the gold fields
  * searches the offline knowledge store (LOCAL_SEARCH=true) with web_search only
  * saves no evidence to a shared store (store=None)
  * counts every LLM call in the claim's TokenMeter, and records the actual tokens, seconds
    and searches with an over-budget flag for each (the budget is a soft limit)
  * never raises: a failure becomes a record with an error and Not Enough Evidence

Claims run in batches of 5, in knowledge-store order, clearing the knowledge-store file cache
between batches. Files under data/eval/runs/<run_name>/ (data/ is gitignored):
    <system>.jsonl     one record per run, appended and flushed as each run finishes
    manifest.json      model, budgets, git commit, claim indices, repeat-slice indices
                       (single_forced joins a finished run: it only appends its invocation
                       here and keeps the run's repeat slice)
    manifest_single_forced.json   model, API host (never a key) and git commit of the
                       single_forced runs
    traces/<system>_<ks_claim_id>_r<repeat>.jsonl
    traces/<system>_<ks_claim_id>_r<repeat>.err<N>.jsonl   trace of a failed run that
                                                           --retry-errors replaced

Resume: a (system, claim, repeat) that already has a record is skipped; --retry-errors reruns
the ones whose record has an error; --retry-tool-failures reruns the ones whose trace has a
"search_skipped" event (a search tool failed and the search was skipped). Both keep the old
trace as .err<N>.jsonl. --repeat N runs the repeat passes 1..N (default: only the
main pass 0). The repeat slice is a stratified 50 of the 200 claims (seed 0).
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import subprocess
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlparse

from src import llm
from src.agents.main_judge import main_judge
from src.agents.sub_judge import sub_judge
from src.baselines.common import claim_from_post
from src.baselines.majority_vote import run_majority_vote
from src.baselines.no_skeptic import run_no_skeptic as run_no_skeptic_claim
from src.baselines.single_agent import MAX_SEARCHES, ROLE, run_single_agent
from src.config import REPO_ROOT, Budgets, load_budgets
from src.eval.averitec import EvalItem, load_averitec, stratified_subset
from src.eval.records import (
    RUNS_DIR,
    RecordEvidence,
    ResultRecord,
    append_record,
    load_records,
)
from src.eval.records import SYSTEMS as SYSTEM_NAMES
from src.graph.claim_graph import build_claim_graph
from src.graph.context import ClaimRun, RunContext
from src.schemas import ClaimResult, DebateResult, EvidenceQuote, MainJudgeVerdict
from src.tools import guard, search
from src.tracing import Tracer

BATCH = 5
REPEAT_SLICE = 50
SEED = 0


def scored_budgets(base: Budgets | None = None) -> Budgets:
    """The shared budgets with the search tools limited to web_search (offline knowledge
    store). Nothing in configs/ changes."""
    base = base or load_budgets()
    return base.model_copy(update={"tools": base.tools.model_copy(
        update={"allowed_search_tools": ["web_search"]})})


@dataclass
class RunConfig:
    run_name: str
    out_dir: Path
    repeat: int = 0
    budgets: Budgets = field(default_factory=scored_budgets)
    model: str | None = None  # None = each agent's own model (MODEL_<AGENT> or REAL_MODEL)

    def trace_file(self, system: str, ks_claim_id: int) -> Path:
        return self.out_dir / "traces" / f"{system}_{ks_claim_id}_r{self.repeat}.jsonl"


@dataclass
class _Frame:
    """What one run needs: the claim, its tracer, its TokenMeter and clock."""

    item: EvalItem
    cfg: RunConfig
    system: str
    tracer: Tracer
    meter: llm.TokenMeter = field(default_factory=llm.TokenMeter)
    started: float = field(default_factory=time.perf_counter)

    def __post_init__(self):
        self.claim = claim_from_post(self.item.post)  # exactly as given, no Claim Finder
        self.run_id = (f"{self.cfg.run_name}-{self.system}-{self.item.ks_claim_id}"
                       f"-r{self.cfg.repeat}")

    def ctx(self, role: str) -> guard.ToolContext:
        return guard.ToolContext(
            run_id=self.run_id, claim_id=self.claim.claim_id, role=role,
            claim_date=self.claim.claim_date, ks_claim_id=self.item.ks_claim_id,
            tracer=self.tracer, budgets=self.cfg.budgets)


def _evidence(items: list[EvidenceQuote]) -> list[RecordEvidence]:
    return [RecordEvidence(id=e.evidence_id, url=e.url, quote=e.quote, stance=e.stance)
            for e in items]


# --------------------------------------------------------------------------------------------
# The four systems: each `_work` returns the record fields that differ by system
# --------------------------------------------------------------------------------------------


def _work_single(f: _Frame) -> dict:
    r = run_single_agent(f.claim, f.ctx(ROLE), max_searches=MAX_SEARCHES, meter=f.meter,
                         started=f.started, model=f.cfg.model)
    return dict(label=r.label, confidence=r.confidence, decided_by=r.decided_by,
                evidence_ids=r.key_evidence_ids, evidence=_evidence(r.evidence),
                stop_reason=r.stop_reason, searches=r.searches, error=r.error)


def _work_single_forced(f: _Frame) -> dict:
    r = run_single_agent(f.claim, f.ctx(ROLE), max_searches=MAX_SEARCHES, meter=f.meter,
                         started=f.started, model=f.cfg.model, force_budget=True)
    return dict(label=r.label, confidence=r.confidence, decided_by=r.decided_by,
                evidence_ids=r.key_evidence_ids, evidence=_evidence(r.evidence),
                stop_reason=r.stop_reason, searches=r.searches, error=r.error)


def _work_majority(f: _Frame) -> dict:
    r = run_majority_vote(f.claim, f.ctx(ROLE), meter=f.meter, started=f.started,
                          model=f.cfg.model)
    return dict(label=r.label, confidence=r.confidence, decided_by=r.decided_by,
                evidence_ids=r.key_evidence_ids, evidence=_evidence(r.evidence),
                stop_reason=r.stop_reason, searches=r.searches, error=r.error,
                votes=[v.model_dump() for v in r.votes])


def _work_no_skeptic(f: _Frame) -> dict:
    r = run_no_skeptic_claim(f.claim, f.ctx("supporter"), meter=f.meter, started=f.started,
                             model=f.cfg.model)
    return dict(label=r.verdict.label, confidence=r.verdict.confidence,
                decided_by=r.verdict.decided_by, evidence_ids=r.verdict.key_evidence_ids,
                evidence=_evidence(r.debate.evidence), stop_reason=r.debate.stop_reason,
                searches=r.searches, error=r.error)


@functools.cache
def _claim_graph():
    return build_claim_graph()


class FullOutcome(NamedTuple):
    """What one full-system run produced, before it becomes record fields."""

    result: ClaimResult  # the claim branch: debate + sub-judge verdict
    verdict: MainJudgeVerdict  # the Main Judge's verdict (one claim)
    rc: RunContext
    run: ClaimRun


def full_outcome(f: _Frame) -> FullOutcome:
    """The full system on one claim: claim graph (debate -> sub-judge), then the Main Judge."""
    claim, idx = f.claim, f.item.ks_claim_id
    # f.meter is the run's top-level meter: the claim's own meter feeds it, so the claim's
    # debate, sub-judge and the Main Judge below all count
    rc = RunContext(run_id=f.run_id, tracer=f.tracer, store=None, budgets=f.cfg.budgets,
                    model=f.cfg.model, meter=f.meter)
    run = rc.claim_run(claim, idx)
    error = None
    # Failure handling copied from check_claim (src/graph/main_graph.py:137-147): a failed
    # claim becomes a Not Enough Evidence rule verdict.
    try:
        out = _claim_graph().invoke({"claim": claim, "ks_claim_id": idx}, context=rc)
        debate, verdict = out["debate"], out["sub_verdict"]
    except Exception as exc:  # recovery: this claim becomes Not Enough Evidence
        error = repr(exc)[:300]
        rc.emit("claim_failed", agent="check_claim", status="error",
                claim_id=claim.claim_id, error=error)
        debate = DebateResult(claim_id=claim.claim_id, claim_text=claim.text, turns=[],
                              evidence=[], stop_reason="error", rounds_completed=0)
        verdict = sub_judge(debate, tracer=rc.tracer, run_id=rc.run_id)  # rule, no LLM
    result = ClaimResult(claim=claim, debate=debate, sub_verdict=verdict,
                         tokens=run.meter.total,
                         seconds=round(time.perf_counter() - run.started, 1), error=error)
    date = claim.claim_date.isoformat() if claim.claim_date else "unknown"
    with llm.scope(claim_id=claim.claim_id, meter=run.meter):
        main = main_judge([result], post_id=claim.post_id, post_date=date, tracer=rc.tracer,
                          run_id=rc.run_id, model=f.cfg.model)
    return FullOutcome(result=result, verdict=main, rc=rc, run=run)


def full_fields(o: FullOutcome) -> dict:
    """The record fields of a full-system run."""
    final, debate = o.verdict.claims[0], o.result.debate
    return dict(label=final.label, confidence=final.confidence, decided_by=final.decided_by,
                evidence_ids=final.key_evidence_ids, evidence=_evidence(debate.evidence),
                stop_reason=debate.stop_reason, searches=sum(o.run.ctx.budget.used.values()),
                error=o.result.error)


def _work_full(f: _Frame) -> dict:
    return full_fields(full_outcome(f))


def _run(system: str, item: EvalItem, cfg: RunConfig, work: Callable[[_Frame], dict]
         ) -> ResultRecord:
    """The part every system shares: the clock, the trace file, the claim's token meter, the
    budget flags and the never-raises rule."""
    os.environ["LOCAL_SEARCH"] = "true"  # AVeriTeC claims search their own knowledge store
    trace = cfg.trace_file(system, item.ks_claim_id)
    trace.unlink(missing_ok=True)  # a rerun starts a fresh trace
    f = _Frame(item=item, cfg=cfg, system=system, tracer=Tracer(trace))
    try:
        out = work(f)
    except Exception as exc:  # last resort: the run becomes an error record
        out = dict(label="Not Enough Evidence", confidence=0, decided_by="rule",
                   evidence_ids=[], evidence=[], stop_reason="error", searches=0,
                   error=repr(exc)[:300])
    seconds = round(time.perf_counter() - f.started, 1)
    debate = cfg.budgets.debate
    return ResultRecord(
        run_name=cfg.run_name, system=system, repeat=cfg.repeat, ks_claim_id=item.ks_claim_id,
        post_id=item.post.post_id, claim_id=f.claim.claim_id, **out,
        input_tokens=f.meter.input_tokens, output_tokens=f.meter.output_tokens,
        total_tokens=f.meter.total, llm_calls=f.meter.calls, seconds=seconds,
        over_budget_tokens=f.meter.total > debate.max_tokens_per_claim,
        over_budget_seconds=seconds > debate.max_seconds_per_claim,
        over_budget_searches=out["searches"] > MAX_SEARCHES,
        trace_path=str(trace.relative_to(cfg.out_dir)), model=cfg.model or llm.default_model())


def run_full(item: EvalItem, cfg: RunConfig) -> ResultRecord:
    return _run("full", item, cfg, _work_full)


def run_single(item: EvalItem, cfg: RunConfig) -> ResultRecord:
    return _run("single", item, cfg, _work_single)


def run_single_forced(item: EvalItem, cfg: RunConfig) -> ResultRecord:
    return _run("single_forced", item, cfg, _work_single_forced)


def run_majority(item: EvalItem, cfg: RunConfig) -> ResultRecord:
    return _run("majority", item, cfg, _work_majority)


def run_no_skeptic(item: EvalItem, cfg: RunConfig) -> ResultRecord:
    return _run("no_skeptic", item, cfg, _work_no_skeptic)


SYSTEMS: dict[str, Callable[[EvalItem, RunConfig], ResultRecord]] = {
    "full": run_full, "single": run_single, "majority": run_majority,
    "no_skeptic": run_no_skeptic, "single_forced": run_single_forced,
}
# Systems added to a run after its main systems: manifest.json keeps the run's setup and only
# gets their invocation; their own setup goes to manifest_<system>.json.
LATE_SYSTEMS = ("single_forced",)


# --------------------------------------------------------------------------------------------
# Running many claims
# --------------------------------------------------------------------------------------------


def keep_failed_trace(trace: Path) -> Path | None:
    """Rename `<name>.jsonl` to `<name>.err<N>.jsonl` (N = first unused number from 1)."""
    if not trace.exists():
        return None
    n = 1
    while (kept := trace.with_name(f"{trace.stem}.err{n}{trace.suffix}")).exists():
        n += 1
    return trace.rename(kept)


def count_skipped_searches(trace: Path) -> int:
    """How many "search_skipped" events a trace file holds (0 if the file is missing)."""
    if not trace.exists():
        return 0
    n = 0
    for line in trace.read_text(encoding="utf-8").splitlines():
        try:
            n += json.loads(line).get("event") == "search_skipped"
        except (json.JSONDecodeError, AttributeError):
            continue  # a torn or non-event line is not a skipped search
    return n


def run_system(system: str, items: list[EvalItem], cfg: RunConfig, *,
               retry_errors: bool = False, retry_tool_failures: bool = False,
               workers: int = 1) -> list[ResultRecord]:
    """Run `system` on `items` (pass `cfg.repeat`), skipping finished claims. Returns the
    records made now. A finished claim is rerun when `retry_errors` and its record has an
    error, or when `retry_tool_failures` and its trace has a skipped search."""
    path = cfg.out_dir / f"{system}.jsonl"
    records = load_records(path)

    def failed(key: tuple[str, int, int], rec: ResultRecord) -> bool:
        return bool((retry_errors and rec.error) or (
            retry_tool_failures and count_skipped_searches(cfg.trace_file(key[0], key[1]))))
    done = {key for key, rec in records.items() if not failed(key, rec)}
    todo = [it for it in sorted(items, key=lambda it: it.ks_claim_id)
            if (system, it.ks_claim_id, cfg.repeat) not in done]
    for it in todo:  # a failed run's trace is kept, not overwritten by its retry
        if (system, it.ks_claim_id, cfg.repeat) in records:
            keep_failed_trace(cfg.trace_file(system, it.ks_claim_id))
    lock = threading.Lock()
    made: list[ResultRecord] = []

    def one(item: EvalItem) -> None:
        rec = SYSTEMS[system](item, cfg)
        skipped = count_skipped_searches(cfg.trace_file(system, item.ks_claim_id))
        with lock:
            append_record(path, rec)
            made.append(rec)
            print(f"[{system} r{rec.repeat}] claim {rec.ks_claim_id}: {rec.label} "
                  f"({rec.stop_reason}, {rec.total_tokens:,} tokens, {rec.seconds}s)"
                  f"{f', {skipped} skipped searches' if skipped else ''}"
                  f"{' ERROR ' + rec.error if rec.error else ''}", flush=True)

    for start in range(0, len(todo), BATCH):
        search._load_ks.cache_clear()  # keep memory small: a batch's knowledge stores go
        batch = todo[start:start + BATCH]
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(one, batch))
        else:
            for item in batch:
                one(item)
    return made


def repeat_slice(items: list[EvalItem], n: int, seed: int = SEED) -> list[int]:
    """ks_claim_ids of a stratified sample of `n` claims (the gold labels only set the
    proportions; they are never shown to a system)."""
    positions = stratified_subset([{"label": it.gold.label} for it in items], n, seed)
    return sorted(items[i].ks_claim_id for i in positions)


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_manifest(cfg: RunConfig, items: list[EvalItem], slice_ids: list[int],
                   invocation: dict) -> dict:
    """Write (or update) manifest.json. The first invocation's repeat slice stays. A system in
    LATE_SYSTEMS joining an existing run only appends its invocation (the run's model, budgets
    and git commit stay as they were)."""
    path = cfg.out_dir / "manifest.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    if old and invocation.get("system") in LATE_SYSTEMS:
        manifest = old | {"invocations": [*old.get("invocations", []), invocation]}
        path.write_text(json.dumps(manifest, indent=1))
        return manifest
    manifest = {
        "run_name": cfg.run_name,
        "created_at": old.get("created_at") or datetime.now().isoformat(timespec="seconds"),
        "model": cfg.model or llm.default_model(),
        "agent_models": {a: llm.model_for(a) for a in (
            "supporter", "skeptic", "evidence_reader", "sub_judge", "main_judge")},
        "budgets": cfg.budgets.model_dump(mode="json"),
        "claim_budget": {"searches": MAX_SEARCHES,
                         "tokens": cfg.budgets.debate.max_tokens_per_claim,
                         "seconds": cfg.budgets.debate.max_seconds_per_claim},
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "claim_indices": sorted(it.ks_claim_id for it in items),
        "repeat_slice": old.get("repeat_slice") or slice_ids,
        "notes": ["no_skeptic: the Supporter prompt still mentions a Skeptic (unchanged)",
                  "scored runs: LOCAL_SEARCH=true, web_search only, store=None"],
        "invocations": [*old.get("invocations", []), invocation],
    }
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1))
    return manifest


def api_host() -> str:
    """Host name of the model API (OPENAI_BASE_URL), never the key or the path."""
    url = os.getenv("OPENAI_BASE_URL")
    if not url:
        return "api.openai.com (default)"
    return urlparse(url).hostname or "unparsed OPENAI_BASE_URL"


def write_system_manifest(cfg: RunConfig, system: str, invocation: dict) -> dict:
    """manifest_<system>.json: the model, API host and git commit this system ran with."""
    path = cfg.out_dir / f"manifest_{system}.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    manifest = {
        "run_name": cfg.run_name,
        "system": system,
        "created_at": old.get("created_at") or datetime.now().isoformat(timespec="seconds"),
        "model": cfg.model or llm.default_model(),
        "agent_models": {a: llm.model_for(a) for a in ("supporter", "sub_judge")},
        "api_host": api_host(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "claim_budget": {"searches": MAX_SEARCHES,
                         "tokens": cfg.budgets.debate.max_tokens_per_claim,
                         "seconds": cfg.budgets.debate.max_seconds_per_claim},
        "invocations": [*old.get("invocations", []), invocation],
    }
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1))
    return manifest


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--system", required=True, choices=SYSTEM_NAMES)
    p.add_argument("--slice", dest="slice_", choices=["all", "repeat50"], default="all")
    p.add_argument("--repeat", type=int, default=0,
                   help="N: run repeat passes 1..N (default 0: only the main pass)")
    p.add_argument("--limit", type=int, default=None, help="only the first N claims")
    p.add_argument("--run-name", required=True)
    p.add_argument("--retry-errors", action="store_true")
    p.add_argument("--retry-tool-failures", action="store_true",
                   help="rerun finished claims whose trace has a search_skipped event")
    p.add_argument("--workers", type=int, default=1, help="claims at the same time (default 1)")
    args = p.parse_args(argv)

    items = load_averitec()
    cfg = RunConfig(run_name=args.run_name, out_dir=RUNS_DIR / args.run_name)
    invocation = {"time": datetime.now().isoformat(timespec="seconds"), "system": args.system,
                  "slice": args.slice_, "repeat": args.repeat, "limit": args.limit,
                  "retry_errors": args.retry_errors,
                  "retry_tool_failures": args.retry_tool_failures, "workers": args.workers}
    manifest = write_manifest(cfg, items, repeat_slice(items, REPEAT_SLICE), invocation)
    if args.system in LATE_SYSTEMS:
        own = write_system_manifest(cfg, args.system, invocation)
        if manifest.get("model") and own["model"] != manifest["model"]:
            print(f"WARNING: model {own['model']} differs from the run's {manifest['model']}")

    chosen = set(manifest["repeat_slice"]) if args.slice_ == "repeat50" else None
    selected = sorted((it for it in items if chosen is None or it.ks_claim_id in chosen),
                      key=lambda it: it.ks_claim_id)[:args.limit]
    passes = list(range(1, args.repeat + 1)) if args.repeat else [0]
    print(f"{args.system}: {len(selected)} claims x passes {passes} -> {cfg.out_dir}")
    for repeat in passes:
        run_system(args.system, selected, replace(cfg, repeat=repeat),
                   retry_errors=args.retry_errors,
                   retry_tool_failures=args.retry_tool_failures, workers=args.workers)


if __name__ == "__main__":
    main()
