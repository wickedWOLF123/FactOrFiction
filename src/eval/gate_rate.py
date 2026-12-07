"""How often the human-review gate would have fired on the scored runs (no model calls).

    uv run python -m src.eval.gate_rate --run-name final

For the full system and no_skeptic (both end in the sub-judge + Main Judge), each run is checked
against the gate rules in configs/budgets.yaml, as src/graph/main_graph.py:gate_reasons applies
them to a claim:
  override        the Main Judge changed the sub-judge's label (counts when review_on_override)
  low confidence  final confidence below gate.min_confidence
The sub-judge's label comes from the run's trace (the "sub_judge" event; records do not hold
it). Each trigger is counted alone (only that one), both, and either (= held for review).
Runs whose branch failed (record error) are listed apart: the graph also holds those.

Scored runs skip the Writer and the Citation Check, so the citation-check trigger cannot be
counted: the held numbers here are a lower bound for the real gate. AVeriTeC posts have one
claim each, so the post-level gate equals the claim-level gate.

Main pass (repeat 0), joined to the AVeriTeC gold by ks_claim_id (scoring only): held runs by
gold label and by correct / wrong, and the gate as an error detector (positive = held, error =
wrong label): precision = wrong among held, recall = held among wrong. A short sweep shows the
same for other confidence thresholds. Writes gate_rate.md and gate_rate.json into the run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import load_budgets
from src.eval.averitec import load_averitec
from src.eval.confusion import ORDER, SHORT
from src.eval.records import RUNS_DIR, ResultRecord, load_kept_run

GATED_SYSTEMS = ("full", "no_skeptic")
SWEEP = (50, 60, 70, 80, 90)
NOTE = ("Scored runs skipped the Writer and the Citation Check, so citation-check failures "
        "cannot be counted; held counts are a lower bound for the real gate.")


def sub_judge_label(trace: Path) -> str | None:
    """top_label of the last "sub_judge" event in a trace file (None if there is none)."""
    if not trace.exists():
        return None
    label = None
    for line in trace.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue  # a torn line is not an event
        if isinstance(event, dict) and event.get("event") == "sub_judge":
            label = (event.get("data") or {}).get("top_label", label)
    return label


def check(r: ResultRecord, sub_label: str | None, *, min_confidence: int,
          review_on_override: bool) -> dict:
    """The gate's view of one run."""
    override = sub_label is not None and r.label != sub_label
    low = r.confidence < min_confidence
    return {"ks_claim_id": r.ks_claim_id, "repeat": r.repeat, "label": r.label,
            "confidence": r.confidence, "sub_judge_label": sub_label,
            "override": override, "low_confidence": low,
            "held": (override and review_on_override) or low, "error": r.error is not None}


def counts(rows: list[dict]) -> dict:
    n = len(rows)
    out = {
        "n": n,
        "override_only": sum(r["override"] and not r["low_confidence"] for r in rows),
        "low_confidence_only": sum(r["low_confidence"] and not r["override"] for r in rows),
        "both": sum(r["override"] and r["low_confidence"] for r in rows),
        "override": sum(r["override"] for r in rows),
        "low_confidence": sum(r["low_confidence"] for r in rows),
        "held": sum(r["held"] for r in rows),
        "branch_error": sum(r["error"] for r in rows),
        "no_sub_judge_label": sum(r["sub_judge_label"] is None for r in rows),
    }
    out["held_rate"] = out["held"] / n if n else None
    return out


def detector(rows: list[dict], key: str = "held") -> dict:
    """The gate as an error detector: positive = flagged by `key`, error = wrong label."""
    tp = sum(r[key] and r["wrong"] for r in rows)
    fp = sum(r[key] and not r["wrong"] for r in rows)
    fn = sum(not r[key] and r["wrong"] for r in rows)
    return {"held_wrong": tp, "held_right": fp, "wrong_not_held": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None}


def analyse(by_system: dict[str, list[ResultRecord]], gold: dict[int, str], run_dir: Path, *,
            min_confidence: int, review_on_override: bool) -> dict:
    out = {}
    for system in GATED_SYSTEMS:
        records = by_system.get(system)
        if not records:
            continue
        rows = [check(r, sub_judge_label(run_dir / r.trace_path) if r.trace_path else None,
                      min_confidence=min_confidence, review_on_override=review_on_override)
                for r in sorted(records, key=lambda r: (r.repeat, r.ks_claim_id))]
        main = [row | {"gold": gold[row["ks_claim_id"]],
                       "wrong": gold[row["ks_claim_id"]] != row["label"]}
                for row in rows if row["repeat"] == 0 and row["ks_claim_id"] in gold]
        sweep = {}
        for t in SWEEP:
            swept = [row | {"held_t": (row["override"] and review_on_override)
                            or row["confidence"] < t} for row in main]
            sweep[str(t)] = {"held": sum(r["held_t"] for r in swept)} | detector(swept, "held_t")
        out[system] = {
            "passes": {str(p): counts([r for r in rows if r["repeat"] == p])
                       for p in sorted({r["repeat"] for r in rows})},
            "all_passes": counts(rows),
            "main_by_gold": {g: counts([r for r in main if r["gold"] == g]) for g in ORDER},
            "main_by_outcome": {"correct": counts([r for r in main if not r["wrong"]]),
                                "wrong": counts([r for r in main if r["wrong"]])},
            "detector": {"held": detector(main), "override": detector(main, "override"),
                         "low_confidence": detector(main, "low_confidence")},
            "threshold_sweep": sweep,
            "held_runs": [{k: r[k] for k in ("ks_claim_id", "label", "confidence",
                                              "sub_judge_label", "override", "low_confidence",
                                              "wrong")} for r in main if r["held"]],
        }
    return out


# --------------------------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------------------------


def _f(x, digits=3) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


COUNT_HEAD = ["| {first} | n | override only | low confidence only | both | held (either) | "
              "held rate | branch error | no sub-judge label |", "|" + "---|" * 9]


def _count_row(label: str, c: dict) -> str:
    return (f"| {label} | {c['n']} | {c['override_only']} | {c['low_confidence_only']} | "
            f"{c['both']} | {c['held']} | {_f(c['held_rate'])} | {c['branch_error']} | "
            f"{c['no_sub_judge_label']} |")


def to_markdown(results: dict, *, min_confidence: int, review_on_override: bool) -> str:
    lines = ["# Human-review gate on the scored runs\n",
             f"Rules (configs/budgets.yaml): confidence below {min_confidence}; Main Judge "
             f"changed the sub-judge's label (review_on_override: "
             f"{str(review_on_override).lower()}).\n", f"**{NOTE}**\n",
             "Branch error: the run failed (record error); the graph would hold it too, but it "
             "is not counted in 'held' here.\n"]
    if not results:
        lines.append("No full or no_skeptic records found.")
    for system, r in results.items():
        lines += [f"## {system}\n", COUNT_HEAD[0].format(first="pass"), COUNT_HEAD[1]]
        lines += [_count_row(p, c) for p, c in r["passes"].items()]
        lines.append(_count_row("all passes", r["all_passes"]))
        lines += ["\nMain pass by gold label and by outcome\n",
                  COUNT_HEAD[0].format(first="group"), COUNT_HEAD[1]]
        lines += [_count_row(f"gold {SHORT[g]}", c) for g, c in r["main_by_gold"].items()]
        lines += [_count_row(k, c) for k, c in r["main_by_outcome"].items()]
        wrong = r["main_by_outcome"]["wrong"]["n"]
        lines += ["\nGate as an error detector (main pass; error = wrong label, "
                  f"{wrong} wrong runs)\n",
                  "| trigger | held and wrong (caught) | held but right | wrong, not held | "
                  "precision | recall |", "|---|---|---|---|---|---|"]
        for k, d in r["detector"].items():
            lines.append(f"| {k} | {d['held_wrong']} | {d['held_right']} | "
                         f"{d['wrong_not_held']} | {_f(d['precision'])} | {_f(d['recall'])} |")
        lines += ["\nOther confidence thresholds (override rule unchanged)\n",
                  "| min_confidence | held | caught | precision | recall |",
                  "|---|---|---|---|---|"]
        for t, d in r["threshold_sweep"].items():
            mark = " (config)" if int(t) == min_confidence else ""
            lines.append(f"| {t}{mark} | {d['held']} | {d['held_wrong']} | "
                         f"{_f(d['precision'])} | {_f(d['recall'])} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def run(run_dir: Path, gold: dict[int, str]) -> dict:
    gate = load_budgets().gate
    kw = {"min_confidence": gate.min_confidence, "review_on_override": gate.review_on_override}
    results = analyse(load_kept_run(run_dir, GATED_SYSTEMS), gold, run_dir, **kw)
    (run_dir / "gate_rate.json").write_text(json.dumps(
        {"note": NOTE, "rules": kw, "systems": results}, indent=1))
    (run_dir / "gate_rate.md").write_text(to_markdown(results, **kw))
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run-name", required=True)
    args = p.parse_args(argv)
    run_dir = RUNS_DIR / args.run_name
    if not run_dir.exists():
        raise SystemExit(f"{run_dir} not found")
    run(run_dir, {it.ks_claim_id: it.gold.label for it in load_averitec()})
    print((run_dir / "gate_rate.md").read_text())
    print(f"Wrote {run_dir / 'gate_rate.md'} and {run_dir / 'gate_rate.json'}")


if __name__ == "__main__":
    main()
