"""Run the smoke posts (configs/smoke_posts.yaml) through the full graph and write a table
you can check by hand. Not the evaluation: it only shows the architecture works end to end.

    uv run python scripts/smoke_posts.py --set online            # Tavily + Wikipedia + Scholar
    uv run python scripts/smoke_posts.py --set offline           # AVeriTeC knowledge store
    uv run python scripts/smoke_posts.py --set online --only titanic,everest
    ... --workers 2     posts run at the same time (LLM calls are capped in budgets.yaml)

Output: traces/smoke_<set>_<time>.md (table + every report) and one JSONL trace per post.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import llm  # noqa: E402
from src.config import CONFIG_DIR  # noqa: E402
from src.graph.main_graph import build_graph  # noqa: E402
from src.graph.run import flush_langsmith, run_post  # noqa: E402
from src.schemas import LABELS, Post  # noqa: E402
from src.tracing import TRACES_DIR  # noqa: E402

SHORT = dict(zip("SRNC", LABELS, strict=True))
LETTER = {v: k for k, v in SHORT.items()}


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def load_posts(which: str) -> list[dict]:
    """-> [{id, kind, post, ks_sources, expect: [(claim, label)], overall}]"""
    spec = yaml.safe_load((CONFIG_DIR / "smoke_posts.yaml").read_text())[which]
    if which == "online":
        return [{"id": s["id"], "kind": s["kind"], "post": Post(text=s["text"], post_id=s["id"]),
                 "ks_sources": None, "overall": s["overall"],
                 "expect": [(e["claim"], SHORT[e["label"]]) for e in s["expect"]]}
                for s in spec]

    from src.agents.report import overall_label
    from src.eval.averitec import load_averitec

    items = {it.ks_claim_id: it for it in load_averitec()}
    posts = []
    for s in spec:
        picked = [items[i] for i in s["idx"]]
        if len(picked) == 1:  # a plain AVeriTeC item
            post, sources = picked[0].post.model_copy(update={"post_id": s["id"]}), None
        else:  # several claims stitched into one post; each claim keeps its own store
            text = " ".join(it.post.text.rstrip(".") + "." for it in picked)
            post = Post(text=text, post_id=s["id"], source="averitec",
                        claim_date=min(it.post.claim_date for it in picked))
            sources = [(it.post.text, it.ks_claim_id) for it in picked]
        expect = [(it.post.text, it.gold.label) for it in picked]  # gold: table only
        posts.append({"id": s["id"], "kind": s["kind"], "post": post, "ks_sources": sources,
                      "expect": expect, "overall": overall_label([x for _, x in expect])})
    return posts


def match(expect: list[tuple[str, str]], claims) -> list[tuple[str, str, object | None]]:
    """Pair each expected claim with the extracted claim that shares the most words."""
    left, rows = list(claims), []
    for text, label in expect:
        best = max(left, key=lambda c: len(words(text) & words(c.claim_text)), default=None)
        if best is not None and words(text) & words(best.claim_text):
            left.remove(best)
        else:
            best = None
        rows.append((text, label, best))
    return rows + [("(not expected)", "-", c) for c in left]


def run_one(spec: dict, graph) -> dict:
    start = time.perf_counter()
    try:
        result = run_post(spec["post"], ks_sources=spec["ks_sources"], name=spec["id"],
                          graph=graph)
    except Exception as exc:  # the smoke run goes on; the table shows the crash
        return {**spec, "crash": repr(exc)[:300], "seconds": time.perf_counter() - start}
    print(f"  done {spec['id']:<20} {result.seconds:5.0f}s  "
          f"{result.state['report'].overall_label}", flush=True)
    return {**spec, "result": result, "seconds": result.seconds}


def write_markdown(which: str, rows: list[dict], path: Path) -> tuple[int, int]:
    out = [f"# Smoke run: {which} search", "",
           f"{datetime.now():%Y-%m-%d %H:%M}, model `{llm.default_model()}`, "
           f"LOCAL_SEARCH={os.environ['LOCAL_SEARCH']}. Not the evaluation; expected labels "
           "are for a quick sanity check.", "",
           "| post | kind | claims found | per-claim (got / expected) | overall got / "
           "expected | gate | s | tokens | searches |", "|---|---|---|---|---|---|---|---|---|"]
    detail, ok_claims, n_claims = [], 0, 0
    for r in rows:
        if "crash" in r:
            out.append(f"| {r['id']} | {r['kind']} | CRASH | {r['crash']} | | | "
                       f"{r['seconds']:.0f} | | |")
            continue
        res = r["result"]
        state, meter = res.state, res.context.meter
        events = [json.loads(x) for x in res.trace_path.read_text().splitlines()]
        searches = [e for e in events if e["event"] == "tool_call" and "query" in e["data"]]
        backends = sorted({str(e["data"].get("backend")) for e in searches
                           if e["data"].get("backend")})
        pairs = match(r["expect"], state["verdict"].claims)
        cells = []
        for _, want, got in pairs:
            g = LETTER[got.label] if got else "missing"
            w = LETTER.get(want, "-")
            n_claims += w != "-"
            ok_claims += g == w
            cells.append(f"{g}/{w}" + ("" if g == w else " ✗"))
        overall = state["report"].overall_label
        gate = ("review: " + "; ".join(res.review_requests[0]["reasons"])
                if res.review_requests else "deliver")
        out.append(
            f"| {r['id']} | {r['kind']} | {len(state['claims'])} | {', '.join(cells) or '-'} | "
            f"{overall} / {r['overall']}{'' if overall == r['overall'] else ' ✗'} | {gate} | "
            f"{r['seconds']:.0f} | {meter.total:,} | {len(searches)} ({', '.join(backends)}) |")

        detail += [f"## {r['id']}", "", f"> {r['post'].text}", "",
                   f"**{state['report'].plain_answer.replace(chr(10), ' / ')}**", ""]
        for want_text, want, got in pairs:
            if got is None:
                detail.append(f"- MISSING expected claim: {want_text} ({want})")
                continue
            sub = "" if not got.overrode_sub_judge else f", sub-judge said {got.sub_judge_label}"
            detail.append(f"- **{got.label}** (expected {want}; confidence {got.confidence}, "
                          f"by {got.decided_by}{sub}): {got.claim_text}  \n  {got.reasoning}")
        for x in state["verdict"].cross_claim:
            detail.append(f"- cross-claim link ({x.kind}): {x.note}")
        stops = [c.debate.stop_reason for c in state.get("claim_results", [])]
        check = state["citations"]
        detail += ["", f"Stop reasons: {stops}. Citation check: "
                   f"{'pass' if check.passed else 'FAIL'} ({check.n_cited} cited, "
                   f"{len(check.issues)} issue(s)). Status: {state.get('status')}. "
                   f"Trace: `{res.trace_path.name}`", "", state["report"].full_report, ""]
    out += ["", f"Per-claim labels matching the expected label: {ok_claims}/{n_claims}", ""]
    path.write_text("\n".join(out + detail), encoding="utf-8")
    return ok_claims, n_claims


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["online", "offline"], required=True)
    ap.add_argument("--only", help="comma-separated post ids")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    os.environ["LOCAL_SEARCH"] = "true" if args.set == "offline" else "false"

    posts = load_posts(args.set)
    if args.only:
        posts = [p for p in posts if p["id"] in args.only.split(",")]
    print(f"{len(posts)} post(s), {args.set} search, model {llm.default_model()}", flush=True)
    graph = build_graph()
    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(lambda p: run_one(p, graph), posts))
    path = TRACES_DIR / f"smoke_{args.set}_{datetime.now():%Y%m%d-%H%M%S}.md"
    ok, n = write_markdown(args.set, rows, path)
    flush_langsmith()
    print(f"\nper-claim labels matching expected: {ok}/{n}\nresults: {path}")


if __name__ == "__main__":
    main()
