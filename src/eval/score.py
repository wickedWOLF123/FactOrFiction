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

Runs on the other datasets (the run's manifest names the dataset; --dataset overrides it) are
joined to that dataset's gold, with its label mapping already applied by the loader. They add:
  * media: the Media Agent's tokens and seconds per claim, files it could not read
  * search: searches per backend, and what the guard dropped (fact-check sites, pages dated
    after the claim): the leakage evidence for live search
  * media effect: `full` against `full_no_media` on the claims both ran

Paired bootstrap (main pass, the claims both systems have): single_forced - single,
full - single_forced and full - single, for accuracy and macro-F1. Each resample draws the
claims once and scores both systems on them (5,000 resamples, seed 0, as in the numbers already
reported; the per-system CI above keeps its own 1,000).
Written to paired_bootstrap.json and appended to metrics.md (only pairs whose files exist).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean, median

from src.eval import datasets
from src.eval.averitec import load_averitec
from src.eval.records import RUNS_DIR, SYSTEMS, ResultRecord, load_records
from src.schemas import LABELS

NEI = "Not Enough Evidence"
BOOTSTRAP_SAMPLES = 1000  # per-system macro-F1 CI
PAIRED_SAMPLES = 5000  # paired comparisons (matches the numbers already reported)
SEED = 0
PAIRS = (("single_forced", "single"), ("full", "single_forced"), ("full", "single"))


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
    if any(r.dataset for r in main):  # runs on the other datasets only
        out |= dataset_extras(main)
    return out


def dataset_extras(main: list[ResultRecord]) -> dict:
    """Media cost and search/leakage counts of the main pass (other datasets only)."""
    with_media = [r for r in main if r.n_media]
    read = [r for r in with_media if r.media_tokens is not None]
    backends: Counter = Counter()
    dropped: Counter = Counter()
    for r in main:
        backends.update(r.search_backends or {})
        dropped.update(r.guard_dropped or {})
    return {
        "media": {
            "n_claims_with_media": len(with_media),
            "n_read_by_media_agent": len(read),
            "tokens": _spread([r.media_tokens for r in read]),
            "seconds": _spread([r.media_seconds or 0.0 for r in read]),
            "files_failed": sum(r.media_failed or 0 for r in read),
        },
        "search": {
            "backends": dict(backends),
            "dropped": dict(dropped),
            "claims_with_fact_check_site_dropped": sum(
                bool((r.guard_dropped or {}).get("fact_check_site")) for r in main),
            "claims_with_after_claim_date_dropped": sum(
                bool((r.guard_dropped or {}).get("after_claim_date")) for r in main),
        },
    }


def media_effect(by_system: dict[str, list[ResultRecord]], gold: dict[int, str]) -> dict | None:
    """`full` (with the Media Agent's text) against `full_no_media` on the media claims both
    ran (main pass). None when one of the two is missing."""
    def main_pass(system: str) -> dict[int, ResultRecord]:
        return {r.ks_claim_id: r for r in by_system.get(system, [])
                if r.repeat == 0 and r.ks_claim_id in gold and r.n_media}
    with_, without = main_pass("full"), main_pass("full_no_media")
    both = sorted(with_.keys() & without.keys())
    if not both:
        return None
    right_with = [with_[k].label == gold[k] for k in both]
    right_without = [without[k].label == gold[k] for k in both]
    pairs = list(zip(right_with, right_without, strict=True))
    return {
        "n_claims": len(both),
        "accuracy_with_media": mean(right_with),
        "accuracy_without_media": mean(right_without),
        "label_changed": sum(with_[k].label != without[k].label for k in both),
        "fixed_by_media": sum(a and not b for a, b in pairs),
        "broken_by_media": sum(b and not a for a, b in pairs),
        "claims": [{"ks_claim_id": k, "gold": gold[k], "with_media": with_[k].label,
                    "without_media": without[k].label} for k in both
                   if with_[k].label != without[k].label],
    }


def score_run(by_system: dict[str, list[ResultRecord]], gold: dict[int, str], **kw) -> dict:
    return {system: score_system(recs, gold, **kw) for system, recs in by_system.items()}


def _accuracy(gold: list[str], pred: list[str]) -> float:
    return sum(g == p for g, p in zip(gold, pred, strict=True)) / len(gold)


def paired_bootstrap(gold: list[str], pred_a: list[str], pred_b: list[str], *,
                     samples: int = PAIRED_SAMPLES, seed: int = SEED) -> dict:
    """a - b on the same claims (lists aligned by claim): point difference, 95% percentile
    interval and the share of resamples where a is not better (difference <= 0)."""
    present = [lab for lab in LABELS if lab in gold]
    out = {"n": len(gold),
           "accuracy": {"a": _accuracy(gold, pred_a), "b": _accuracy(gold, pred_b)},
           "macro_f1": {"a": macro_f1(gold, pred_a, present),
                        "b": macro_f1(gold, pred_b, present)}}
    rng = random.Random(seed)
    n = len(gold)
    diffs: dict[str, list[float]] = {"accuracy": [], "macro_f1": []}
    for _ in range(samples):
        pick = [rng.randrange(n) for _ in range(n)]
        g = [gold[i] for i in pick]
        a, b = [pred_a[i] for i in pick], [pred_b[i] for i in pick]
        labs = [lab for lab in LABELS if lab in g]
        diffs["accuracy"].append(_accuracy(g, a) - _accuracy(g, b))
        diffs["macro_f1"].append(macro_f1(g, a, labs) - macro_f1(g, b, labs))
    for metric, ds in diffs.items():
        m = out[metric]
        m["diff"] = m["a"] - m["b"]
        m["ci95"] = [percentile(ds, 2.5), percentile(ds, 97.5)]
        m["share_diff_le_0"] = sum(d <= 0 for d in ds) / len(ds)
    return out


def paired_comparisons(by_system: dict[str, list[ResultRecord]], gold: dict[int, str], *,
                       samples: int = PAIRED_SAMPLES, seed: int = SEED) -> dict:
    """PAIRS whose two systems both have main-pass records, on their shared claims."""
    main = {s: {r.ks_claim_id: r.label for r in recs if r.repeat == 0 and r.ks_claim_id in gold}
            for s, recs in by_system.items()}
    out = {}
    for a, b in PAIRS:
        shared = sorted(main.get(a, {}).keys() & main.get(b, {}).keys())
        if shared:
            out[f"{a} - {b}"] = paired_bootstrap(
                [gold[k] for k in shared], [main[a][k] for k in shared],
                [main[b][k] for k in shared], samples=samples, seed=seed)
    return out


def paired_markdown(pairs: dict) -> str:
    lines = ["\n## Paired bootstrap (main pass, shared claims)\n",
             "| comparison | n | accuracy a / b | accuracy diff (95% CI) | P(diff <= 0) | "
             "macro-F1 a / b | macro-F1 diff (95% CI) | P(diff <= 0) |",
             "|" + "---|" * 8]
    for name, p in pairs.items():
        acc, f1 = p["accuracy"], p["macro_f1"]
        lines.append(
            f"| {name} | {p['n']} | {_f(acc['a'])} / {_f(acc['b'])} | {acc['diff']:+.3f} "
            f"({acc['ci95'][0]:+.3f} to {acc['ci95'][1]:+.3f}) | {_f(acc['share_diff_le_0'])} | "
            f"{_f(f1['a'])} / {_f(f1['b'])} | {f1['diff']:+.3f} "
            f"({f1['ci95'][0]:+.3f} to {f1['ci95'][1]:+.3f}) | {_f(f1['share_diff_le_0'])} |")
    lines.append(f"\n{PAIRED_SAMPLES:,} resamples of the shared claims, seed {SEED}; both "
                 "systems are scored on the same resampled claims. P(diff <= 0) is the share "
                 "of resamples where a is not better than b.")
    return "\n".join(lines) + "\n"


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
    lines += _dataset_markdown(metrics, done)
    return "\n".join(lines) + "\n"


def _dataset_markdown(metrics: dict, done: dict) -> list[str]:
    """Media, search and media-effect sections (nothing for an AVeriTeC run)."""
    extra = {s: m for s, m in done.items() if "search" in m}
    if not extra:
        return []
    lines = ["\n### Media and live search\n",
             "| system | claims with media | read by Media Agent | media tokens mean | "
             "media seconds mean | files not read | searches by backend | "
             "dropped: fact-check site | dropped: after claim date | dropped: other |",
             "|" + "---|" * 10]
    for s, m in extra.items():
        md, se = m["media"], m["search"]
        d = se["dropped"]
        other = sum(v for k, v in d.items() if k not in ("fact_check_site", "after_claim_date"))
        backends = ", ".join(f"{k}: {v}" for k, v in sorted(se["backends"].items())) or "-"
        lines.append(
            f"| {s} | {md['n_claims_with_media']} | {md['n_read_by_media_agent']} | "
            f"{_f(md['tokens']['mean'], 0)} | {_f(md['seconds']['mean'], 1)} | "
            f"{md['files_failed']} | {backends} | {d.get('fact_check_site', 0)} "
            f"({se['claims_with_fact_check_site_dropped']} claims) | "
            f"{d.get('after_claim_date', 0)} "
            f"({se['claims_with_after_claim_date_dropped']} claims) | {other} |")
    lines.append("\nMedia tokens and seconds are part of the token and second totals above. "
                 "The single agent and majority vote read the image inside their own calls, so "
                 "their media cost is not separate. Dropped = search results the guard removed.")
    effect = metrics.get("media_effect")
    if effect:
        lines += [
            "\n### What the media text adds (full vs full_no_media, same claims)\n",
            "| claims | accuracy with media text | accuracy without | label changed | "
            "fixed by media | broken by media |", "|---|---|---|---|---|---|",
            f"| {effect['n_claims']} | {_f(effect['accuracy_with_media'])} | "
            f"{_f(effect['accuracy_without_media'])} | {effect['label_changed']} | "
            f"{effect['fixed_by_media']} | {effect['broken_by_media']} |"]
        if effect["claims"]:
            lines += ["\n| claim | gold | with media text | without |", "|---|---|---|---|"]
            lines += [f"| {c['ks_claim_id']} | {c['gold']} | {c['with_media']} | "
                      f"{c['without_media']} |" for c in effect["claims"]]
    return lines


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
    effect = media_effect(by_system, gold)
    if effect is not None:
        metrics["media_effect"] = effect  # not a system: to_markdown skips it (no "n")
    pairs = paired_comparisons(by_system, gold)
    md = to_markdown(metrics)
    if pairs:
        md += paired_markdown(pairs)
        (run_dir / f"paired_bootstrap{suffix}.json").write_text(json.dumps(pairs, indent=1))
    (run_dir / f"metrics{suffix}.json").write_text(json.dumps(metrics, indent=1))
    (run_dir / f"metrics{suffix}.md").write_text(md)
    return metrics


def load_gold(dataset: str = datasets.DEFAULT) -> dict[int, str]:
    """ks_claim_id -> gold label (one of our four) for a dataset's frozen subset."""
    return {it.ks_claim_id: it.gold.label for it in load_items(dataset)}


def load_items(dataset: str = datasets.DEFAULT) -> list:
    return load_averitec() if dataset == datasets.DEFAULT else datasets.DATASETS[dataset].load()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run-name", required=True)
    p.add_argument("--exclude-run", metavar="NAME",
                   help="drop the claims found in data/eval/runs/NAME/*.jsonl; writes "
                        "metrics_excl_NAME.json and .md instead of the normal files")
    p.add_argument("--dataset", choices=sorted(datasets.DATASETS),
                   help="default: the dataset named in the run's manifest (else averitec)")
    args = p.parse_args(argv)
    run_dir = RUNS_DIR / args.run_name
    if not run_dir.exists():
        raise SystemExit(f"{run_dir} not found")
    exclude_dir = RUNS_DIR / args.exclude_run if args.exclude_run else None
    if exclude_dir is not None and not exclude_dir.exists():
        raise SystemExit(f"{exclude_dir} not found")
    gold = load_gold(args.dataset or datasets.dataset_of_run(run_dir))
    score_dir(run_dir, gold, exclude_dir=exclude_dir)
    suffix = f"_excl_{args.exclude_run}" if args.exclude_run else ""
    print((run_dir / f"metrics{suffix}.md").read_text())
    print(f"Wrote {run_dir / f'metrics{suffix}.json'} and {run_dir / f'metrics{suffix}.md'}")


if __name__ == "__main__":
    main()
