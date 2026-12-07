"""How much of the equal budget each system actually used (no model calls).

    uv run python -m src.eval.budget_use --run-name final

Reads data/eval/runs/<run_name>/<system>.jsonl (every system file present, single_forced
included) and writes budget_use.md and budget_use.json next to them. A (system, claim, repeat)
that appears twice (an errored run that was retried) keeps its last row without an error.

Per system and pass (repeat): mean / median / p95 of searches, tokens, seconds and LLM calls;
runs that used all 8 searches; runs that used 2 or fewer; stop reasons; the share of the
60K-token budget used (from configs/budgets.yaml).

Main pass only (repeat 0), joined to the AVeriTeC gold by ks_claim_id (the gold is used here
for scoring only, as in score.py): the same numbers split by gold label and by correct / wrong.
Single agents (single, single_forced): accuracy of runs that stopped on "enough" versus the
rest, accuracy per stop reason, and the searches used by runs that ended Not Enough Evidence.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from src.baselines.single_agent import MAX_SEARCHES
from src.config import load_budgets
from src.eval.averitec import load_averitec
from src.eval.confusion import ORDER, SHORT
from src.eval.records import RUNS_DIR, ResultRecord, load_kept_run
from src.eval.score import NEI, _spread

FIELDS = {"searches": "searches", "tokens": "total_tokens", "seconds": "seconds",
          "llm_calls": "llm_calls"}
FEW_SEARCHES = 2
SINGLE_AGENTS = ("single", "single_forced")


def usage(records: list[ResultRecord], *, max_searches: int = MAX_SEARCHES,
          max_tokens: int) -> dict:
    """Budget numbers for a group of runs."""
    n = len(records)
    out: dict = {"n": n}
    if not n:
        return out
    for name, attr in FIELDS.items():
        out[name] = _spread([getattr(r, attr) for r in records])
    out |= {
        "all_searches": sum(r.searches >= max_searches for r in records),
        "few_searches": sum(r.searches <= FEW_SEARCHES for r in records),
        "token_share": _spread([r.total_tokens / max_tokens for r in records]),
        "over_token_budget": sum(r.total_tokens > max_tokens for r in records),
        "stop_reasons": dict(Counter(r.stop_reason for r in records).most_common()),
        "n_errors": sum(r.error is not None for r in records),
    }
    return out


def _accuracy(records: list[ResultRecord], gold: dict[int, str]) -> float | None:
    return mean(gold[r.ks_claim_id] == r.label for r in records) if records else None


def single_agent_extras(main: list[ResultRecord], gold: dict[int, str]) -> dict:
    enough = [r for r in main if r.stop_reason == "enough"]
    rest = [r for r in main if r.stop_reason != "enough"]
    nei = [r for r in main if r.label == NEI]
    by_stop: dict[str, list[ResultRecord]] = {}
    for r in main:
        by_stop.setdefault(r.stop_reason, []).append(r)
    return {
        "enough": {"n": len(enough), "accuracy": _accuracy(enough, gold)},
        "not_enough": {"n": len(rest), "accuracy": _accuracy(rest, gold)},
        "accuracy_by_stop_reason": {s: {"n": len(rs), "accuracy": _accuracy(rs, gold)}
                                    for s, rs in sorted(by_stop.items())},
        "nei_runs": {"n": len(nei), "searches": _spread([r.searches for r in nei]),
                     "searches_histogram": dict(sorted(Counter(r.searches for r in nei).items())),
                     "all_searches": sum(r.searches >= MAX_SEARCHES for r in nei)},
    }


def analyse(by_system: dict[str, list[ResultRecord]], gold: dict[int, str], *,
            max_tokens: int) -> dict:
    out = {}
    for system, records in by_system.items():
        kw = {"max_tokens": max_tokens}
        passes = sorted({r.repeat for r in records})
        main = [r for r in records if r.repeat == 0 and r.ks_claim_id in gold]
        correct = [r for r in main if gold[r.ks_claim_id] == r.label]
        wrong = [r for r in main if gold[r.ks_claim_id] != r.label]
        out[system] = {
            "passes": {str(p): usage([r for r in records if r.repeat == p], **kw)
                       for p in passes},
            "main_by_gold": {g: usage([r for r in main if gold[r.ks_claim_id] == g], **kw)
                             | {"accuracy": _accuracy(
                                 [r for r in main if gold[r.ks_claim_id] == g], gold)}
                             for g in ORDER},
            "main_by_outcome": {"correct": usage(correct, **kw), "wrong": usage(wrong, **kw)},
        }
        if system in SINGLE_AGENTS:
            out[system]["single_agent"] = single_agent_extras(main, gold)
    return out


# --------------------------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------------------------


def _f(x, digits=1) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def _s(spread: dict, digits=1) -> str:
    return "/".join(_f(spread[k], digits) for k in ("mean", "median", "p95"))


def _row(label: str, u: dict, extra: str = "") -> str:
    if not u["n"]:
        return f"| {label} | 0 |" + " - |" * 8 + extra
    stops = ", ".join(f"{k}: {v}" for k, v in u["stop_reasons"].items())
    return (f"| {label} | {u['n']} | {_s(u['searches'])} | {_s(u['tokens'], 0)} | "
            f"{_s(u['seconds'])} | {_s(u['llm_calls'])} | {u['all_searches']} | "
            f"{u['few_searches']} | {_f(u['token_share']['mean'] * 100, 0)}% / "
            f"{_f(u['token_share']['p95'] * 100, 0)}% | {stops} |{extra}")


HEAD = ("| {first} | n | searches mean/med/p95 | tokens mean/med/p95 | seconds mean/med/p95 | "
        "LLM calls mean/med/p95 | used all {max} | used <= {few} | token budget used mean / "
        "p95 | stop reasons |{extra_head}\n|" + "---|" * 10 + "{extra_sep}")


def to_markdown(results: dict, *, max_tokens: int) -> str:
    head = dict(max=MAX_SEARCHES, few=FEW_SEARCHES)
    lines = ["# Budget use\n",
             f"Budget per claim: {MAX_SEARCHES} searches, {max_tokens:,} tokens (soft limit, "
             "checked after each search round except the last). Duplicate rows of a retried "
             "run: the last row without an error is kept.\n",
             "## Per system and pass\n",
             HEAD.format(first="system / pass", extra_head="", extra_sep="", **head)]
    for system, r in results.items():
        for p, u in r["passes"].items():
            lines.append(_row(f"{system} / {p}", u))
    for system, r in results.items():
        lines += [f"\n## {system}: main pass split by gold label\n",
                  HEAD.format(first="gold", extra_head=" accuracy |", extra_sep="---|",
                              **head)]
        for g, u in r["main_by_gold"].items():
            lines.append(_row(SHORT[g], u, f" {_f(u['accuracy'], 3)} |"))
        lines += ["", HEAD.format(first="outcome", extra_head="", extra_sep="", **head)]
        for k, u in r["main_by_outcome"].items():
            lines.append(_row(k, u))
        extras = r.get("single_agent")
        if extras:
            e, ne, nei = extras["enough"], extras["not_enough"], extras["nei_runs"]
            lines += [f"\n### {system}: stopping and Not Enough Evidence\n",
                      f"- stopped on \"enough\": {e['n']} runs, accuracy {_f(e['accuracy'], 3)}",
                      f"- every other stop: {ne['n']} runs, accuracy {_f(ne['accuracy'], 3)}",
                      "- accuracy by stop reason: " + ", ".join(
                          f"{s} {_f(v['accuracy'], 3)} (n={v['n']})"
                          for s, v in extras["accuracy_by_stop_reason"].items()),
                      f"- runs that ended Not Enough Evidence: {nei['n']}; searches used "
                      f"mean/med/p95 {_s(nei['searches']) if nei['n'] else '-'}; used all "
                      f"{MAX_SEARCHES}: {nei['all_searches']}; searches -> runs: "
                      + (", ".join(f"{k}: {v}" for k, v in nei["searches_histogram"].items())
                         or "-")]
    return "\n".join(lines) + "\n"


def run(run_dir: Path, gold: dict[int, str]) -> dict:
    max_tokens = load_budgets().debate.max_tokens_per_claim
    results = analyse(load_kept_run(run_dir), gold, max_tokens=max_tokens)
    (run_dir / "budget_use.json").write_text(json.dumps(results, indent=1))
    (run_dir / "budget_use.md").write_text(to_markdown(results, max_tokens=max_tokens))
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run-name", required=True)
    args = p.parse_args(argv)
    run_dir = RUNS_DIR / args.run_name
    if not run_dir.exists():
        raise SystemExit(f"{run_dir} not found")
    run(run_dir, {it.ks_claim_id: it.gold.label for it in load_averitec()})
    print((run_dir / "budget_use.md").read_text())
    print(f"Wrote {run_dir / 'budget_use.md'} and {run_dir / 'budget_use.json'}")


if __name__ == "__main__":
    main()
