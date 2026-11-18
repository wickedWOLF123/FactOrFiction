"""Score a run: join its records to the AVeriTeC gold labels and compute the metrics.

    uv run python -m src.eval.score --run-name main [--exclude-run NAME]

Reads data/eval/runs/<run_name>/<system>.jsonl, writes metrics.json and metrics.md next to
them. The gold labels are joined here, by ks_claim_id; records never contain them.
--exclude-run NAME drops every claim that appears in data/eval/runs/NAME/*.jsonl (for example
claims used to tune the prompts) and writes metrics_excl_NAME.json / .md instead.

Per system (accuracy, F1 and the cost numbers use the main pass, repeat 0):
  * accuracy; macro-F1 over the labels present in the gold, with a 95% bootstrap CI (claims
    resampled, fixed seed); precision / recall / F1 per label; the confusion matrix; the
    accuracy of always answering Refuted, as a reference. A zero division counts as 0.
  * evidence: the share of non-Not-Enough-Evidence verdicts with at least one valid key
    evidence id (an id in the record's own evidence list), and the share of CORRECT non-NEI
    verdicts with none ("right label, no valid evidence")
  * cost and speed: mean / median / p95 of tokens, seconds and searches; over-budget counts
  * stop reasons, error rate
  * repeat agreement on the claims run more than once (all passes, the repeat slice): the share
    of claims whose passes all gave the same label, and the mean pairwise agreement
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean, median

from src.eval.averitec import load_averitec
from src.eval.records import RUNS_DIR, SYSTEMS, ResultRecord, load_records
from src.schemas import LABELS

NEI = "Not Enough Evidence"
BOOTSTRAP_SAMPLES = 1000
SEED = 0


def percentile(values: list[float], q: float) -> float:
    """q in [0, 100], linear interpolation between the closest ranks."""
    xs = sorted(values)
    pos = (len(xs) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _prf(gold: list[str], pred: list[str], label: str) -> dict:
    tp = sum(g == label and p == label for g, p in zip(gold, pred, strict=True))
    n_pred, n_gold = pred.count(label), gold.count(label)
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "support": n_gold,
            "predicted": n_pred}


def macro_f1(gold: list[str], pred: list[str], labels: list[str]) -> float:
    return mean(_prf(gold, pred, lab)["f1"] for lab in labels)


def bootstrap_ci(gold: list[str], pred: list[str], labels: list[str], *,
                 samples: int = BOOTSTRAP_SAMPLES, seed: int = SEED) -> tuple[float, float]:
    """95% percentile interval of macro-F1 over resampled claims. Each resample averages over
    the labels present in ITS gold (same rule as the point estimate)."""
    rng = random.Random(seed)
    n = len(gold)
    scores = []
    for _ in range(samples):
        pick = [rng.randrange(n) for _ in range(n)]
        g, p = [gold[i] for i in pick], [pred[i] for i in pick]
        scores.append(macro_f1(g, p, [lab for lab in labels if lab in g]))
    return percentile(scores, 2.5), percentile(scores, 97.5)


def _spread(values: list[float]) -> dict:
    if not values:
        return {"mean": None, "median": None, "p95": None}
    return {"mean": mean(values), "median": median(values), "p95": percentile(values, 95)}


def _valid_evidence(r: ResultRecord) -> bool:
    known = {e.id for e in r.evidence}
    return any(i in known for i in r.evidence_ids)


def repeat_agreement(records: list[ResultRecord]) -> dict | None:
    """Agreement between the passes of claims that were run more than once."""
    by_claim: dict[int, list[str]] = {}
    for r in sorted(records, key=lambda r: r.repeat):
        by_claim.setdefault(r.ks_claim_id, []).append(r.label)
    multi = {k: v for k, v in by_claim.items() if len(v) > 1}
    if not multi:
        return None
    pairwise = [mean(a == b for a, b in combinations(v, 2)) for v in multi.values()]
    return {"n_claims": len(multi), "passes": max(len(v) for v in multi.values()),
            "all_same": mean(len(set(v)) == 1 for v in multi.values()),
            "pairwise": mean(pairwise)}


def score_system(records: list[ResultRecord], gold: dict[int, str], *,
                 samples: int = BOOTSTRAP_SAMPLES, seed: int = SEED) -> dict:
    """Metrics for one system. `gold` maps ks_claim_id -> gold label."""
    main = [r for r in records if r.repeat == 0 and r.ks_claim_id in gold]
    y_true = [gold[r.ks_claim_id] for r in main]
    y_pred = [r.label for r in main]
    n = len(main)
    out: dict = {"n": n, "n_unmatched": sum(r.repeat == 0 for r in records) - n}
    if n == 0:
        return out | {"repeat_agreement": repeat_agreement(records)}

    present = [lab for lab in LABELS if lab in y_true]
    lo, hi = bootstrap_ci(y_true, y_pred, present, samples=samples, seed=seed)
    correct = [g == p for g, p in zip(y_true, y_pred, strict=True)]
    non_nei = [r for r in main if r.label != NEI]
    right = [r for r, ok in zip(main, correct, strict=True) if ok and r.label != NEI]
    right_no_ev = [r for r in right if not _valid_evidence(r)]
    out |= {
        "accuracy": sum(correct) / n,
        "macro_f1": macro_f1(y_true, y_pred, present),
        "macro_f1_ci95": [lo, hi],
        "macro_f1_labels": present,
        "always_refuted_accuracy": y_true.count("Refuted") / n,
        "per_label": {lab: _prf(y_true, y_pred, lab) for lab in LABELS},
        "confusion": {g: {p: sum(a == g and b == p for a, b in zip(y_true, y_pred, strict=True))
                          for p in LABELS} for g in LABELS},
        "evidence": {
            "n_non_nei": len(non_nei),
            "share_with_valid_evidence": (
                sum(_valid_evidence(r) for r in non_nei) / len(non_nei) if non_nei else None),
            "n_right_non_nei": len(right),
            "n_right_no_valid_evidence": len(right_no_ev),
            "right_no_valid_evidence_rate": len(right_no_ev) / len(right) if right else None,
        },
        "cost": {
            "tokens": _spread([r.total_tokens for r in main]),
            "seconds": _spread([r.seconds for r in main]),
            "searches": _spread([r.searches for r in main]),
            "over_budget": sum(r.over_budget for r in main),
            "over_budget_tokens": sum(r.over_budget_tokens for r in main),
            "over_budget_seconds": sum(r.over_budget_seconds for r in main),
            "over_budget_searches": sum(r.over_budget_searches for r in main),
        },
        "stop_reasons": dict(Counter(r.stop_reason for r in main)),
        "n_errors": sum(r.error is not None for r in main),
        "error_rate": sum(r.error is not None for r in main) / n,
        "repeat_agreement": repeat_agreement(records),
    }
    return out


def score_run(by_system: dict[str, list[ResultRecord]], gold: dict[int, str], **kw) -> dict:
    return {system: score_system(recs, gold, **kw) for system, recs in by_system.items()}


# --------------------------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------------------------


def _f(x, digits=3) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def to_markdown(metrics: dict) -> str:
    done = {s: m for s, m in metrics.items() if m.get("n")}
    lines = ["| system | n | accuracy | macro-F1 (95% CI) | always-Refuted | valid evidence | "
             "right, no evidence | tokens mean/med/p95 | seconds mean/med/p95 | "
             "searches mean | over budget | errors | repeat agreement |",
             "|" + "---|" * 13]
    for s, m in done.items():
        c, e, ra = m["cost"], m["evidence"], m["repeat_agreement"]
        agreement = "-" if ra is None else f"{_f(ra['all_same'])} / {_f(ra['pairwise'])}"
        lines.append(
            f"| {s} | {m['n']} | {_f(m['accuracy'])} | {_f(m['macro_f1'])} "
            f"({_f(m['macro_f1_ci95'][0])}-{_f(m['macro_f1_ci95'][1])}) | "
            f"{_f(m['always_refuted_accuracy'])} | {_f(e['share_with_valid_evidence'])} | "
            f"{_f(e['right_no_valid_evidence_rate'])} | "
            f"{_f(c['tokens']['mean'], 0)}/{_f(c['tokens']['median'], 0)}/"
            f"{_f(c['tokens']['p95'], 0)} | "
            f"{_f(c['seconds']['mean'], 1)}/{_f(c['seconds']['median'], 1)}/"
            f"{_f(c['seconds']['p95'], 1)} | {_f(c['searches']['mean'], 1)} | "
            f"{c['over_budget']} | {m['n_errors']} ({_f(m['error_rate'])}) | {agreement} |")
    lines.append("\nRepeat agreement: share of claims with the same label in every pass / "
                 "mean pairwise agreement.")
    for s, m in done.items():
        lines += [f"\n### {s}\n", "| label | precision | recall | F1 | support |",
                  "|---|---|---|---|---|"]
        for lab, p in m["per_label"].items():
            lines.append(f"| {lab} | {_f(p['precision'])} | {_f(p['recall'])} | "
                         f"{_f(p['f1'])} | {p['support']} |")
        lines += ["\nConfusion matrix (rows: gold, columns: predicted)\n",
                  "| gold \\ predicted | " + " | ".join(LABELS) + " |",
                  "|---|" + "---|" * len(LABELS)]
        for g, row in m["confusion"].items():
            lines.append(f"| {g} | " + " | ".join(str(row[p]) for p in LABELS) + " |")
        stops = ", ".join(f"{k}: {v}" for k, v in sorted(m["stop_reasons"].items()))
        lines.append(f"\nStop reasons: {stops}")
    return "\n".join(lines) + "\n"


def load_run(run_dir: Path | str) -> dict[str, list[ResultRecord]]:
    run_dir = Path(run_dir)
    return {s: list(load_records(run_dir / f"{s}.jsonl").values()) for s in SYSTEMS
            if (run_dir / f"{s}.jsonl").exists()}


def excluded_claims(exclude_dir: Path | str) -> set[int]:
    """Every ks_claim_id that appears in any *.jsonl file of another run folder."""
    return {key[1] for f in Path(exclude_dir).glob("*.jsonl") for key in load_records(f)}


def score_dir(run_dir: Path | str, gold: dict[int, str], *,
              exclude_dir: Path | str | None = None) -> dict:
    """Score a run folder and write metrics.json and metrics.md into it. With `exclude_dir`,
    claims found in that run are dropped (all passes) and the files are named
    metrics_excl_<run name>.json / .md, so the normal files are not overwritten."""
    run_dir = Path(run_dir)
    by_system = load_run(run_dir)
    suffix = ""
    if exclude_dir is not None:
        drop = excluded_claims(exclude_dir)
        by_system = {s: [r for r in recs if r.ks_claim_id not in drop]
                     for s, recs in by_system.items()}
        suffix = f"_excl_{Path(exclude_dir).name}"
    metrics = score_run(by_system, gold)
    (run_dir / f"metrics{suffix}.json").write_text(json.dumps(metrics, indent=1))
    (run_dir / f"metrics{suffix}.md").write_text(to_markdown(metrics))
    return metrics


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run-name", required=True)
    p.add_argument("--exclude-run", metavar="NAME",
                   help="drop the claims found in data/eval/runs/NAME/*.jsonl; writes "
                        "metrics_excl_NAME.json and .md instead of the normal files")
    args = p.parse_args(argv)
    run_dir = RUNS_DIR / args.run_name
    if not run_dir.exists():
        raise SystemExit(f"{run_dir} not found")
    exclude_dir = RUNS_DIR / args.exclude_run if args.exclude_run else None
    if exclude_dir is not None and not exclude_dir.exists():
        raise SystemExit(f"{exclude_dir} not found")
    gold = {it.ks_claim_id: it.gold.label for it in load_averitec()}
    score_dir(run_dir, gold, exclude_dir=exclude_dir)
    suffix = f"_excl_{args.exclude_run}" if args.exclude_run else ""
    print((run_dir / f"metrics{suffix}.md").read_text())
    print(f"Wrote {run_dir / f'metrics{suffix}.json'} and {run_dir / f'metrics{suffix}.md'}")


if __name__ == "__main__":
    main()
