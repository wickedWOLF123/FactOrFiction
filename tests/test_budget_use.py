"""Offline tests for the budget-use report, on a tiny hand-checked example."""

import json
from types import SimpleNamespace

import pytest

from src.eval import budget_use
from src.eval.records import ResultRecord, append_record, load_kept_records

S, R = "Supported", "Refuted"
C, N = "Conflicting Evidence/Cherrypicking", "Not Enough Evidence"
GOLD = {1: R, 2: R, 3: S, 4: N}
MAX_TOKENS = 1000


def rec(ks, label, *, system="single", repeat=0, searches=2, tokens=100, seconds=1.0,
        calls=3, stop="enough", error=None):
    return ResultRecord(
        run_name="t", system=system, repeat=repeat, ks_claim_id=ks, post_id=f"p{ks}",
        claim_id=f"c{ks}", label=label, confidence=50, decided_by="llm", evidence_ids=[],
        evidence=[], stop_reason=stop, searches=searches, total_tokens=tokens, seconds=seconds,
        llm_calls=calls, error=error)


def single_records():
    return [rec(1, R, searches=2, tokens=200, stop="enough"),          # right
            rec(2, S, searches=8, tokens=800, stop="max_rounds"),      # wrong
            rec(3, S, searches=1, tokens=100, stop="enough"),          # right
            rec(4, N, searches=4, tokens=1200, stop="no_queries"),     # right, NEI, over budget
            rec(1, N, repeat=1, searches=8, tokens=600, stop="max_rounds")]


def test_usage_per_pass():
    res = budget_use.analyse({"single": single_records()}, GOLD, max_tokens=MAX_TOKENS)
    p0 = res["single"]["passes"]["0"]
    assert p0["n"] == 4 and p0["searches"]["mean"] == pytest.approx(15 / 4)
    assert p0["searches"]["median"] == pytest.approx(3)
    assert (p0["all_searches"], p0["few_searches"], p0["over_token_budget"]) == (1, 2, 1)
    assert p0["token_share"]["mean"] == pytest.approx(0.575)
    assert p0["stop_reasons"] == {"enough": 2, "max_rounds": 1, "no_queries": 1}
    assert res["single"]["passes"]["1"]["n"] == 1


def test_splits_by_gold_and_outcome_use_the_main_pass():
    res = budget_use.analyse({"single": single_records()}, GOLD, max_tokens=MAX_TOKENS)["single"]
    assert res["main_by_gold"][R]["n"] == 2 and res["main_by_gold"][R]["accuracy"] == 0.5
    assert res["main_by_gold"][C] == {"n": 0, "accuracy": None}
    assert res["main_by_outcome"]["correct"]["n"] == 3
    assert res["main_by_outcome"]["wrong"]["searches"]["mean"] == 8


def test_single_agent_extras():
    res = budget_use.analyse({"single": single_records()}, GOLD, max_tokens=MAX_TOKENS)
    x = res["single"]["single_agent"]
    assert x["enough"] == {"n": 2, "accuracy": 1.0}
    assert x["not_enough"] == {"n": 2, "accuracy": 0.5}
    assert x["nei_runs"]["n"] == 1 and x["nei_runs"]["searches_histogram"] == {4: 1}
    assert x["accuracy_by_stop_reason"]["max_rounds"] == {"n": 1, "accuracy": 0.0}


def test_other_systems_get_no_single_agent_extras():
    full = [r.model_copy(update={"system": "full"}) for r in single_records()]
    assert "single_agent" not in budget_use.analyse({"full": full}, GOLD,
                                                    max_tokens=MAX_TOKENS)["full"]


def test_a_retried_error_keeps_the_successful_row(tmp_path):
    path = tmp_path / "single.jsonl"
    append_record(path, rec(1, N, error="boom", stop="error"))
    append_record(path, rec(1, R))
    append_record(path, rec(2, N, error="boom", stop="error"))
    append_record(path, rec(2, R))
    append_record(path, rec(2, N, error="again", stop="error"))  # a later failed retry
    append_record(path, rec(3, N, error="only", stop="error"))
    kept = load_kept_records(path)
    assert kept[("single", 1, 0)].label == R and kept[("single", 2, 0)].error is None
    assert kept[("single", 3, 0)].error == "only"


def test_run_writes_both_files_and_includes_single_forced(tmp_path, monkeypatch):
    monkeypatch.setattr(budget_use, "load_budgets", lambda: SimpleNamespace(
        debate=SimpleNamespace(max_tokens_per_claim=MAX_TOKENS)))
    for r in single_records():
        append_record(tmp_path / "single.jsonl", r)
        append_record(tmp_path / "single_forced.jsonl",
                      r.model_copy(update={"system": "single_forced", "searches": 8}))
    res = budget_use.run(tmp_path, GOLD)
    assert set(res) == {"single", "single_forced"}
    assert res["single_forced"]["passes"]["0"]["all_searches"] == 4
    assert "single_agent" in res["single_forced"]
    data = json.loads((tmp_path / "budget_use.json").read_text())
    assert data["single_forced"]["passes"]["0"]["n"] == 4
    md = (tmp_path / "budget_use.md").read_text()
    assert "| single_forced / 0 | 4 |" in md and "stopped on \"enough\"" in md
    assert "## single: main pass split by gold label" in md


def test_cli_missing_run(tmp_path, monkeypatch):
    monkeypatch.setattr(budget_use, "RUNS_DIR", tmp_path)
    with pytest.raises(SystemExit):
        budget_use.main(["--run-name", "nope"])
