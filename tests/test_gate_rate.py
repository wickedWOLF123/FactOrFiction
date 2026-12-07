"""Offline tests for the gate trigger-rate report (hand-made records and traces)."""

import json
from types import SimpleNamespace

import pytest

from src.eval import gate_rate
from src.eval.records import ResultRecord, append_record

S, R = "Supported", "Refuted"
C, N = "Conflicting Evidence/Cherrypicking", "Not Enough Evidence"
GOLD = {1: R, 2: R, 3: S, 4: S, 5: N, 6: R}

# claim: (final label, confidence, sub-judge label or None for no trace)
FULL = {1: (R, 90, R),    # right, not held
        2: (S, 80, R),    # wrong, override
        3: (S, 40, S),    # right, low confidence
        4: (R, 50, S),    # wrong, override + low confidence
        5: (S, 95, S),    # wrong, not held
        6: (R, 70, None)}  # right, no trace -> no override known


def write_run(tmp_path, system="full", error_on=()):
    for k, (label, conf, sub) in FULL.items():
        trace = f"traces/{system}_{k}_r0.jsonl"
        if sub is not None:
            path = tmp_path / trace
            path.parent.mkdir(parents=True, exist_ok=True)
            rows = [{"event": "llm_call", "agent": "sub_judge", "data": {}},
                    {"event": "sub_judge", "agent": "sub_judge", "data": {"top_label": sub}},
                    {"event": "main_judge", "agent": "main_judge", "data": {}}]
            path.write_text("\n".join(json.dumps(r) for r in rows) + "\n{torn")
        append_record(tmp_path / f"{system}.jsonl", ResultRecord(
            run_name="t", system=system, ks_claim_id=k, post_id=f"p{k}", claim_id=f"c{k}",
            label=label, confidence=conf, decided_by="llm", evidence_ids=[], evidence=[],
            stop_reason="max_rounds", trace_path=trace,
            error="boom" if k in error_on else None))


def analyse(tmp_path, review_on_override=True):
    from src.eval.records import load_kept_run
    return gate_rate.analyse(load_kept_run(tmp_path, gate_rate.GATED_SYSTEMS), GOLD, tmp_path,
                             min_confidence=60, review_on_override=review_on_override)


def test_sub_judge_label_comes_from_the_trace(tmp_path):
    write_run(tmp_path)
    assert gate_rate.sub_judge_label(tmp_path / "traces/full_2_r0.jsonl") == R
    assert gate_rate.sub_judge_label(tmp_path / "traces/missing.jsonl") is None


def test_each_trigger_alone_both_and_either(tmp_path):
    write_run(tmp_path)
    c = analyse(tmp_path)["full"]["passes"]["0"]
    assert (c["n"], c["override_only"], c["low_confidence_only"], c["both"], c["held"]) == \
        (6, 1, 1, 1, 3)
    assert c["held_rate"] == pytest.approx(0.5) and c["no_sub_judge_label"] == 1


def test_splits_and_error_detector(tmp_path):
    write_run(tmp_path, error_on=(5,))
    r = analyse(tmp_path)["full"]
    assert r["main_by_gold"][R]["held"] == 1 and r["main_by_gold"][S]["held"] == 2
    assert r["main_by_outcome"]["wrong"]["n"] == 3 and r["main_by_outcome"]["wrong"]["held"] == 2
    d = r["detector"]["held"]
    assert (d["held_wrong"], d["held_right"], d["wrong_not_held"]) == (2, 1, 1)
    assert d["precision"] == pytest.approx(2 / 3) and d["recall"] == pytest.approx(2 / 3)
    assert r["detector"]["override"]["precision"] == 1.0
    assert r["all_passes"]["branch_error"] == 1
    assert [h["ks_claim_id"] for h in r["held_runs"]] == [2, 3, 4]


def test_threshold_sweep(tmp_path):
    write_run(tmp_path)
    sweep = analyse(tmp_path)["full"]["threshold_sweep"]
    assert sweep["60"]["held"] == 3 and sweep["50"]["held"] == 3 and sweep["80"]["held"] == 4
    assert sweep["90"]["held"] == 4  # claim 1 sits at 90: not below it
    assert sweep["80"]["held_wrong"] == 2 and sweep["80"]["recall"] == pytest.approx(2 / 3)


def test_override_rule_switched_off(tmp_path):
    write_run(tmp_path)
    c = analyse(tmp_path, review_on_override=False)["full"]["passes"]["0"]
    assert c["held"] == 2 and c["override"] == 2  # still counted, not held


def test_run_writes_files_with_the_citation_note_and_both_judged_systems(tmp_path, monkeypatch):
    monkeypatch.setattr(gate_rate, "load_budgets", lambda: SimpleNamespace(
        gate=SimpleNamespace(min_confidence=60, review_on_override=True)))
    write_run(tmp_path)
    write_run(tmp_path, system="no_skeptic")
    append_record(tmp_path / "single.jsonl", ResultRecord(
        run_name="t", system="single", ks_claim_id=1, post_id="p", claim_id="c", label=R,
        confidence=10, decided_by="llm", evidence_ids=[], evidence=[], stop_reason="enough"))
    res = gate_rate.run(tmp_path, GOLD)
    assert set(res) == {"full", "no_skeptic"}
    data = json.loads((tmp_path / "gate_rate.json").read_text())
    assert "Citation Check" in data["note"] and data["rules"]["min_confidence"] == 60
    md = (tmp_path / "gate_rate.md").read_text()
    assert "skipped the Writer and the Citation Check" in md and "## no_skeptic" in md
    assert "| 0 | 6 | 1 | 1 | 1 | 3 | 0.500 |" in md
