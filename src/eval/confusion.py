"""Confusion matrices and error lists for a scored run (no model calls).

    uv run python -m src.eval.confusion --run-name final [--exclude-run pilot20]

Joins the main pass (repeat 0) of data/eval/runs/<run_name>/<system>.jsonl to the gold of the
run's dataset (AVeriTeC unless the manifest or --dataset says otherwise) by ks_claim_id; the
gold is used here for scoring only. Writes into <run>/confusion/:
  confusion.md                  four-label and binary tables, all claims and the claims left
                                after dropping the tuning run (--exclude-run)
  heatmap_full.png / heatmap_single.png / heatmap_single_forced.png (when that system has
                                records)   4x4 count heatmaps, one style, one color scale
  errors_full_vs_single.csv     claims where the full system and the single agent disagree

Binary view: positive = predicted Refuted; gold Refuted is positive, every other gold label
is negative.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from src.eval import datasets
from src.eval.averitec import load_averitec
from src.eval.records import RUNS_DIR, SYSTEMS
from src.eval.score import excluded_claims, load_run

# Matrix order requested for reporting (not the order of src.schemas.LABELS).
ORDER = ("Supported", "Refuted", "Conflicting Evidence/Cherrypicking", "Not Enough Evidence")
SHORT = {"Supported": "Supported", "Refuted": "Refuted",
         "Conflicting Evidence/Cherrypicking": "Conflicting", "Not Enough Evidence": "NEI"}
REFUTED, SUPPORTED = "Refuted", "Supported"
TITLES = {"full": "Full system", "single": "Single agent",
          "full_no_media": "Full system, no media text",
          "single_forced": "Single agent (forced budget)"}
CMAP = "Greys"  # every heatmap uses the same colormap (matches the slides)


def _div(a: int, b: int) -> float:
    return a / b if b else 0.0


def confusion_matrix(gold: list[str], pred: list[str]) -> dict[str, dict[str, int]]:
    """matrix[gold][pred] = count, over ORDER."""
    m = {g: dict.fromkeys(ORDER, 0) for g in ORDER}
    for g, p in zip(gold, pred, strict=True):
        m[g][p] += 1
    return m


def per_label(matrix: dict[str, dict[str, int]]) -> dict[str, dict]:
    out = {}
    for lab in ORDER:
        tp = matrix[lab][lab]
        n_gold = sum(matrix[lab].values())
        n_pred = sum(matrix[g][lab] for g in ORDER)
        precision, recall = _div(tp, n_pred), _div(tp, n_gold)
        out[lab] = {
            "predicted": n_pred, "gold": n_gold, "tp": tp, "fp": n_pred - tp,
            "fn": n_gold - tp, "precision": precision, "recall": recall,
            "f1": _div(2 * precision * recall, precision + recall),
        }
    return out


def binary_view(gold: list[str], pred: list[str]) -> dict:
    """Flagged-as-false view. A zero division counts as 0."""
    pairs = list(zip(gold, pred, strict=True))
    tp = sum(g == REFUTED and p == REFUTED for g, p in pairs)
    fp = sum(g != REFUTED and p == REFUTED for g, p in pairs)
    fn = sum(g == REFUTED and p != REFUTED for g, p in pairs)
    tn = sum(g != REFUTED and p != REFUTED for g, p in pairs)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "fp_rate": _div(fp, fp + tn), "fn_rate": _div(fn, fn + tp),
        "precision": _div(tp, tp + fp), "recall": _div(tp, tp + fn),
        "true_called_false": sum(g == SUPPORTED and p == REFUTED for g, p in pairs),
    }


def analyse(by_system: dict, gold: dict[int, str], keep: set[int] | None = None) -> dict:
    """Per system: n, matrix, per-label table and binary view for repeat 0. `keep` limits the
    claims (None = all)."""
    out = {}
    for system, records in by_system.items():
        main = [r for r in records if r.repeat == 0 and r.ks_claim_id in gold
                and (keep is None or r.ks_claim_id in keep)]
        g, p = [gold[r.ks_claim_id] for r in main], [r.label for r in main]
        matrix = confusion_matrix(g, p)
        out[system] = {"n": len(main), "matrix": matrix, "per_label": per_label(matrix),
                       "binary": binary_view(g, p)}
    return out


def disagreements(by_system: dict, items: dict) -> list[dict]:
    """Claims (repeat 0) where the full system and the single agent give different labels."""
    full = {r.ks_claim_id: r.label for r in by_system.get("full", []) if r.repeat == 0}
    single = {r.ks_claim_id: r.label for r in by_system.get("single", []) if r.repeat == 0}
    return [{"ks_claim_id": k, "claim": items[k].post.text, "gold": items[k].gold.label,
             "full": full[k], "single": single[k]}
            for k in sorted(full.keys() & single.keys() & items.keys()) if full[k] != single[k]]


# --------------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------------


def _matrix_md(matrix: dict) -> list[str]:
    lines = ["| gold \\ predicted | " + " | ".join(SHORT[p] for p in ORDER) + " |",
             "|---|" + "---|" * len(ORDER)]
    lines += [f"| {SHORT[g]} | " + " | ".join(str(matrix[g][p]) for p in ORDER) + " |"
              for g in ORDER]
    return lines


def to_markdown(results: dict[str, dict], title: str) -> str:
    lines = [f"## {title}"]
    for system, r in results.items():
        lines += [f"\n### {system} (n={r['n']})\n", "Confusion matrix (rows: gold, columns: "
                  "predicted)\n", *_matrix_md(r["matrix"]), "",
                  "| label | predicted | gold | TP | FP | FN | precision | recall | F1 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for lab, p in r["per_label"].items():
            lines.append(f"| {SHORT[lab]} | {p['predicted']} | {p['gold']} | {p['tp']} | "
                         f"{p['fp']} | {p['fn']} | {p['precision']:.3f} | {p['recall']:.3f} | "
                         f"{p['f1']:.3f} |")
    lines += ["\n### Flagged as false (positive = predicted Refuted; gold positive = Refuted)\n",
              "| system | n | TP | FP | FN | TN | FP rate | FN rate | precision | recall | "
              "true claim called false |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for system, r in results.items():
        b = r["binary"]
        lines.append(f"| {system} | {r['n']} | {b['tp']} | {b['fp']} | {b['fn']} | {b['tn']} | "
                     f"{b['fp_rate']:.3f} | {b['fn_rate']:.3f} | {b['precision']:.3f} | "
                     f"{b['recall']:.3f} | {b['true_called_false']} |")
    lines.append("\nFP rate = FP / all non-false claims; FN rate = FN / all false claims; "
                 "'true claim called false' = gold Supported, predicted Refuted.")
    return "\n".join(lines) + "\n"


def write_heatmaps(results: dict[str, dict], out_dir: Path) -> list[Path]:
    """One PNG per system in TITLES, counts in each cell, one shared color scale."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vmax = max(r["matrix"][g][p] for s in TITLES if s in results
               for r in [results[s]] for g in ORDER for p in ORDER)
    paths = []
    for system, title in TITLES.items():
        if system not in results:
            continue
        m = results[system]["matrix"]
        fig, ax = plt.subplots(figsize=(5.5, 4.6))
        im = ax.imshow([[m[g][p] for p in ORDER] for g in ORDER], cmap=CMAP, vmin=0, vmax=vmax)
        ax.set_xticks(range(len(ORDER)), [SHORT[p] for p in ORDER])
        ax.set_yticks(range(len(ORDER)), [SHORT[g] for g in ORDER])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Gold")
        ax.set_title(title)
        for i, g in enumerate(ORDER):
            for j, p in enumerate(ORDER):
                ax.text(j, i, m[g][p], ha="center", va="center",
                        color="white" if m[g][p] > vmax / 2 else "black")
        fig.colorbar(im, ax=ax, label="Claims")
        fig.tight_layout()
        path = out_dir / f"heatmap_{system}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths


def write_errors_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["ks_claim_id", "claim", "gold", "full", "single"])
        w.writeheader()
        w.writerows(rows)


def run(run_dir: Path, items: list, exclude_dir: Path | None = None) -> dict:
    by_system = {s: recs for s, recs in load_run(run_dir).items() if s in SYSTEMS}
    gold = {it.ks_claim_id: it.gold.label for it in items}
    out_dir = run_dir / "confusion"
    out_dir.mkdir(exist_ok=True)
    everything = analyse(by_system, gold)
    md = to_markdown(everything, "All claims")
    results = {"all": everything}
    if exclude_dir is not None:
        keep = set(gold) - excluded_claims(exclude_dir)
        clean = analyse(by_system, gold, keep)
        md += "\n" + to_markdown(clean, f"Without the {len(gold) - len(keep)} tuning claims "
                                        f"({exclude_dir.name})")
        results["clean"] = clean
    (out_dir / "confusion.md").write_text(md, encoding="utf-8")
    write_errors_csv(disagreements(by_system, {it.ks_claim_id: it for it in items}),
                     out_dir / "errors_full_vs_single.csv")
    try:
        write_heatmaps(everything, out_dir)
    except ModuleNotFoundError as e:
        raise SystemExit(f"Wrote confusion.md and the csv, but no heatmaps: {e}") from e
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run-name", required=True)
    p.add_argument("--exclude-run", metavar="NAME", help="tuning run whose claims are dropped")
    p.add_argument("--dataset", choices=sorted(datasets.DATASETS),
                   help="default: the dataset named in the run's manifest (else averitec)")
    args = p.parse_args(argv)
    run_dir = RUNS_DIR / args.run_name
    exclude_dir = RUNS_DIR / args.exclude_run if args.exclude_run else None
    for d in (run_dir, exclude_dir):
        if d is not None and not d.exists():
            raise SystemExit(f"{d} not found")
    dataset = args.dataset or datasets.dataset_of_run(run_dir)
    items = load_averitec() if dataset == datasets.DEFAULT else datasets.DATASETS[dataset].load()
    run(run_dir, items, exclude_dir)
    print(f"Wrote {run_dir / 'confusion'}")


if __name__ == "__main__":
    main()
