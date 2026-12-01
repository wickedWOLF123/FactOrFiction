"""Run one post through the whole LangGraph pipeline and print each stage:

    Post -> Media Agent -> Claim Finder -> [per claim, in parallel: debate -> Sub-judge]
         -> Main Judge -> Report -> Citation Check -> Gate (-> human review) -> deliver

    uv run python scripts/run_pipeline.py 100             # 100th item of the AVeriTeC subset
    uv run python scripts/run_pipeline.py --idx 0         # by original dev.json index
    uv run python scripts/run_pipeline.py --text "The Eiffel Tower is in Berlin."   # live post
    ... --text "Is this real?" --media screenshot.png --media clip.mp3   # with media
    ... --media clip.mp4  # media only (empty text); audio needs: uv sync --extra audio
    ... --review ask      # answer the human-review question yourself (default: auto-approve)
    ... --quiet           # skip the debate transcripts

AVeriTeC items search their knowledge store (LOCAL_SEARCH=true); --text / --media posts search
the live web (LOCAL_SEARCH=false: Tavily + Wikipedia + Semantic Scholar).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import llm  # noqa: E402
from src.agents.debate import print_debate  # noqa: E402
from src.agents.media import MediaRejected, check_limits, inspect_file  # noqa: E402
from src.eval.averitec import load_averitec  # noqa: E402
from src.graph.run import RunResult, auto_approve, flush_langsmith, run_post  # noqa: E402
from src.schemas import LABELS, Post  # noqa: E402


def header(title: str) -> None:
    print(f"\n{'=' * 90}\n{title}\n{'=' * 90}")


def ask_on_stdin(request: dict) -> dict:
    header("HUMAN REVIEW NEEDED")
    for r in request["reasons"]:
        print(f"  reason: {r}")
    print(f"\n{request['plain_answer']}\n")
    for n, c in enumerate(request["claims"], start=1):
        print(f"  [{n}] {c['label']} ({c['confidence']})  {c['claim']}")
    action = input("\napprove / edit / reject? [approve] ").strip().lower() or "approve"
    labels = {}
    if action == "edit":
        for n, c in enumerate(request["claims"], start=1):
            pick = input(f"  claim {n} label (1-4 = {' | '.join(LABELS)}; enter = keep): ")
            if pick.strip() in {"1", "2", "3", "4"}:
                labels[c["claim_id"]] = LABELS[int(pick) - 1]
    return {"action": action if action in {"approve", "edit", "reject"} else "approve",
            "labels": labels, "note": input("note (optional): ").strip() if labels else ""}


def print_result(result: RunResult, *, quiet: bool = False, gold: str | None = None) -> None:
    state = result.state
    results = sorted(state.get("claim_results", []), key=lambda r: r.claim.rank)

    notes = state.get("media_notes") or []
    if notes:
        header("0. MEDIA AGENT")
        for n, note in enumerate(notes, start=1):
            print(f"  [{n}] {note.kind}" + (f"  FAILED: {note.error}" if note.error else ""))
            if note.visible_text:
                print(f"      image text: {note.visible_text}")
            if note.description:
                print(f"      description: {note.description}")
            if note.transcript:
                cut = "  (cut to the limit)" if note.truncated else ""
                print(f"      transcript ({note.language}, {note.seconds:g}s{cut}): "
                      f"{note.transcript}")
    if state.get("status") == "not_checked":
        header("NOT CHECKED")
        print("  The post has no text and none of its media could be read.")
        print(f"  trace: {result.trace_path}")
        return

    header("1. CLAIM FINDER")
    for c in state["claims"]:
        print(f"  [{c.rank + 1}] {c.text}\n      from: \"{c.original_span}\"")
    if not state["claims"]:
        print("  no checkable claims")

    for n, r in enumerate(results, start=1):
        header(f"2.{n} DEBATE + SUB-JUDGE  claim {n}: {r.claim.text}")
        if r.error:
            print(f"  BRANCH FAILED: {r.error}")
        if not quiet:
            print_debate(r.claim, r.debate)
        else:
            print(f"stop_reason={r.debate.stop_reason}  rounds={r.debate.rounds_completed}  "
                  f"evidence={len(r.debate.evidence)}")
        v = r.sub_verdict
        print(f"\nsub-judge ({v.decided_by}): stronger_side={v.stronger_side}"
              f"{'  (MISMATCH with top label)' if v.side_label_mismatch else ''}")
        print("  " + "  ".join(f"{k}={v.weights[k]}" for k in LABELS))
        print(f"  {v.reasoning}")
        print(f"  ({r.seconds:.0f}s, {r.tokens:,} tokens)")

    if state.get("verdict") and state["verdict"].claims:
        header("3. MAIN JUDGE")
        number = {c.claim_id: n for n, c in enumerate(state["verdict"].claims, start=1)}
        for x in state["verdict"].cross_claim:
            print(f"  link ({x.kind}) claims {[number[i] for i in x.claim_ids]}: {x.note}")
        for n, c in enumerate(state["verdict"].claims, start=1):
            changed = f"  (sub-judge said {c.sub_judge_label})" if c.overrode_sub_judge else ""
            print(f"  [{n}] {c.label}  confidence={c.confidence}  by={c.decided_by}{changed}")
            print(f"      {c.reasoning}")

    report = state["report"]
    header(f"4. REPORT  (written by: {report.written_by})")
    print(report.plain_answer)
    print()
    for n, row in enumerate(report.claim_rows, start=1):
        print(f"  [{n}] {row.label}: {row.claim_text}\n      {row.reason}\n"
              f"      evidence: {', '.join(row.evidence_ids) or '-'}")
    print(f"\n{report.full_report}")

    check = state["citations"]
    header(f"5. CITATION CHECK: {'PASS' if check.passed else 'FAIL'} ({check.n_cited} cited)")
    for i in check.issues:
        print(f"  {'BLOCKING' if i.blocking else 'note    '} {i.problem:<16} {i.evidence_id} "
              f"in {i.where}")

    header("6. GATE")
    for request in result.review_requests:
        print("  sent to human review:")
        for reason in request["reasons"]:
            print(f"    - {reason}")
    review = state.get("review")
    if review:
        print(f"  review: {review.action} by {review.reviewer}  {review.note}")
    print(f"  status: {state.get('status')}")

    header("7. TRACE")
    events = [json.loads(line) for line in result.trace_path.read_text().splitlines()]
    by_agent: dict[str, list[float]] = {}
    for e in events:
        if e["event"] == "llm_call":
            a = by_agent.setdefault(e["agent"], [0, 0, 0.0])
            a[0] += 1
            a[1] += (e.get("input_tokens") or 0) + (e.get("output_tokens") or 0)
            a[2] += (e.get("latency_ms") or 0) / 1000
    for agent, (calls, tokens, secs) in by_agent.items():
        print(f"  {agent:<16} {calls:>2} calls  {tokens:>7,} tokens  {secs:6.1f}s")
    searches = [e for e in events if e["event"] == "tool_call" and "query" in e["data"]]
    backends = sorted({str(e["data"].get("backend")) for e in searches})
    errors = [e for e in events if e.get("status") == "error"]
    print(f"  searches: {len(searches)} ({', '.join(backends)})   error events: {len(errors)}")
    for e in errors[:8]:
        print(f"    {e['event']} {e.get('agent')}: {str(e['data'].get('error', e['data']))[:140]}")

    header("RESULT")
    print(f"overall: {report.overall_label}   per claim: "
          f"{[c.label for c in state['verdict'].claims]}")
    if gold:
        print(f"gold label (for you only): {gold}")
    meter = result.context.meter
    print(f"total: {result.seconds:.0f}s, {meter.total:,} tokens, {meter.calls} LLM calls, "
          f"model {llm.default_model()}")
    print(f"trace: {result.trace_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pos", nargs="?", type=int, help="1-based position in the 200-claim subset")
    ap.add_argument("--idx", type=int, help="original dev.json index instead")
    ap.add_argument("--text", help="a live post (searches the web instead of AVeriTeC)")
    ap.add_argument("--date", help="post date YYYY-MM-DD for --text (default: none)")
    ap.add_argument("--media", action="append", default=[],
                    help="image / audio / video file sent with the post (repeatable)")
    ap.add_argument("--review", choices=["auto", "ask"], default="auto")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    gold = None
    if args.text is not None or args.media:
        try:
            media = [inspect_file(p) for p in args.media]
            check_limits(media)
        except MediaRejected as exc:
            raise SystemExit(str(exc)) from None
        os.environ["LOCAL_SEARCH"] = "false"
        post = Post(text=args.text or "", media=media,
                    claim_date=date.fromisoformat(args.date) if args.date else None)
        name = "live"
    else:
        os.environ["LOCAL_SEARCH"] = "true"  # AVeriTeC claims search their knowledge store
        items = load_averitec()
        if args.idx is not None:
            item = next((it for it in items if it.ks_claim_id == args.idx), None)
        elif args.pos and 1 <= args.pos <= len(items):
            item = items[args.pos - 1]
        else:
            raise SystemExit(f"give a subset position 1-{len(items)}, --idx or --text")
        if item is None:
            raise SystemExit(f"--idx {args.idx} is not in the subset")
        post, gold, name = item.post, item.gold.label, f"averitec_{item.ks_claim_id}"

    header(f"POST  ({name}, model {llm.default_model()}, "
           f"LOCAL_SEARCH={os.environ['LOCAL_SEARCH']})")
    print(f"{post.text}\nclaim date: {post.claim_date}")
    for m in post.media:
        print(f"media: {m.kind} ({m.mime}) {m.path}")
    result = run_post(post, name=name,
                      review=ask_on_stdin if args.review == "ask" else auto_approve)
    print_result(result, quiet=args.quiet, gold=gold)
    flush_langsmith()


if __name__ == "__main__":
    main()
