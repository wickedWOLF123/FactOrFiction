"""Offline tests for the scorer, on a small hand-checked example (no real data, no model)."""

import json

import pytest

from src.eval import score
from src.eval.records import RecordEvidence, ResultRecord, append_record
from src.schemas import LABELS

R, S, N, C = "Refuted", "Supported", "Not Enough Evidence", "Conflicting Evidence/Cherrypicking"

# claim:       1  2  3  4  5  6  7  8
GOLD = dict(zip(range(1, 9), [R, R, R, R, S, S, N, C], strict=True))
PRED = [R, R, S, N, S, R, N, R]
TOKENS = [100, 200, 300, 400, 500, 600, 700, 1000]
EVIDENCE = ["valid", "invalid", "valid", "none", "valid", "none", "none", "valid"]
STOPS = ["max_rounds"] * 5 + ["enough"] * 2 + ["error"]


def rec(ks, label, *, repeat=0, tokens=100, seconds=1.0, searches=2, ev="valid",
        stop="max_rounds", error=None, **flags):
    evidence = [RecordEvidence(id=f"ev_{ks}", url="https://x.example", quote="q", stance="refutes")]
    ids = {"valid": [f"ev_{ks}"], "invalid": ["ev_missing"], "none": []}[ev]
    return ResultRecord(
        run_name="t", system="single", repeat=repeat, ks_claim_id=ks, post_id=f"p{ks}",
        claim_id=f"c{ks}", label=label, confidence=50, decided_by="llm", evidence_ids=ids,
        evidence=evidence, stop_reason=stop, total_tokens=tokens, seconds=seconds,
        searches=searches, error=error, **flags)


def main_records():
    out = []
    for i in range(8):
        ks = i + 1
        out.append(rec(
            ks, PRED[i], tokens=TOKENS[i], seconds=float(ks), ev=EVIDENCE[i], stop=STOPS[i],
            searches=10 if ks == 8 else 2, error="boom" if ks == 8 else None,
            over_budget_tokens=ks == 3, over_budget_searches=ks == 8))
    return out


@pytest.fixture
def scored():
    repeats = [rec(1, R, repeat=1), rec(1, R, repeat=2), rec(2, S, repeat=1),
               rec(2, R, repeat=2)]
    return score.score_system(main_records() + repeats, GOLD)


def test_accuracy_f1_and_reference(scored):
    assert scored["n"] == 8 and scored["n_unmatched"] == 0
    assert scored["accuracy"] == pytest.approx(4 / 8)  # claims 1, 2, 5, 7 are right
    assert scored["always_refuted_accuracy"] == pytest.approx(4 / 8)
    assert scored["macro_f1_labels"] == [S, R, N, C]
    assert scored["macro_f1"] == pytest.approx((0.5 + 0.5 + 2 / 3 + 0) / 4)


def test_per_label_precision_recall_f1(scored):
    p = scored["per_label"]
    assert p[R] == {"precision": 0.5, "recall": 0.5, "f1": 0.5, "support": 4, "predicted": 4}
    assert p[S] == {"precision": 0.5, "recall": 0.5, "f1": 0.5, "support": 2, "predicted": 2}
    assert p[N]["precision"] == 0.5 and p[N]["recall"] == 1.0
    assert p[N]["f1"] == pytest.approx(2 / 3) and p[N]["predicted"] == 2
    assert p[C] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 1, "predicted": 0}


def test_confusion_matrix(scored):
    c = scored["confusion"]
    assert c[R] == {S: 1, R: 2, N: 1, C: 0}
    assert c[S] == {S: 1, R: 1, N: 0, C: 0}
    assert c[N] == {S: 0, R: 0, N: 1, C: 0}
    assert c[C] == {S: 0, R: 1, N: 0, C: 0}
    assert sum(sum(row.values()) for row in c.values()) == 8


def test_evidence_metrics(scored):
    e = scored["evidence"]
    # non-NEI verdicts: claims 1, 2, 3, 5, 6, 8; with a valid key id: 1, 3, 5, 8
    assert e["n_non_nei"] == 6 and e["share_with_valid_evidence"] == pytest.approx(4 / 6)
    # right and non-NEI: claims 1, 2, 5 (claim 7 is a right NEI); claim 2's id does not exist
    assert (e["n_right_non_nei"], e["n_right_no_valid_evidence"]) == (3, 1)
    assert e["right_no_valid_evidence_rate"] == pytest.approx(1 / 3)


def test_cost_and_speed(scored):
    c = scored["cost"]
    assert c["tokens"] == {"mean": 475, "median": 450, "p95": pytest.approx(895)}
    assert c["seconds"] == {"mean": 4.5, "median": 4.5, "p95": pytest.approx(7.65)}
    assert c["searches"] == {"mean": 3, "median": 2, "p95": pytest.approx(7.2)}
    assert (c["over_budget"], c["over_budget_tokens"], c["over_budget_searches"],
            c["over_budget_seconds"]) == (2, 1, 1, 0)


def test_stop_reasons_and_error_rate(scored):
    assert scored["stop_reasons"] == {"max_rounds": 5, "enough": 2, "error": 1}
    assert (scored["n_errors"], scored["error_rate"]) == (1, 1 / 8)


def test_repeat_agreement_uses_every_pass_but_accuracy_only_the_main_one(scored):
    # claim 1: R R R (all agree); claim 2: R S R (1 of 3 pairs agree)
    assert scored["repeat_agreement"] == {
        "n_claims": 2, "passes": 3, "all_same": 0.5, "pairwise": pytest.approx((1 + 1 / 3) / 2)}
    assert scored["n"] == 8  # repeats are not extra claims


def test_bootstrap_interval_is_fixed_by_its_seed_and_brackets_sensible_values(scored):
    lo, hi = scored["macro_f1_ci95"]
    assert 0 <= lo <= hi <= 1
    again = score.score_system(main_records(), GOLD)
    assert again["macro_f1_ci95"] == scored["macro_f1_ci95"]  # same seed, same interval
    other = score.score_system(main_records(), GOLD, seed=1)["macro_f1_ci95"]
    assert other != scored["macro_f1_ci95"]


def test_a_perfect_run_has_a_degenerate_interval():
    recs = [rec(k, g) for k, g in GOLD.items()]
    m = score.score_system(recs, GOLD)
    assert (m["accuracy"], m["macro_f1"], m["macro_f1_ci95"]) == (1.0, 1.0, [1.0, 1.0])


def test_macro_f1_only_counts_labels_present_in_the_gold():
    gold = {1: R, 2: R, 3: S}
    m = score.score_system([rec(1, R), rec(2, S), rec(3, S)], gold)
    assert m["macro_f1_labels"] == [S, R]
    # S: P 1/2 R 1 F1 2/3; R: P 1 R 1/2 F1 2/3; the absent labels would only add zeros
    assert m["macro_f1"] == pytest.approx(2 / 3)


def test_records_without_gold_are_counted_not_scored():
    m = score.score_system([rec(1, R), rec(99, R)], {1: R})
    assert (m["n"], m["n_unmatched"], m["accuracy"]) == (1, 1, 1.0)


def test_no_records_do_not_crash():
    assert score.score_system([], GOLD)["n"] == 0


def test_percentile_interpolates():
    assert score.percentile([1, 2, 3, 4], 50) == 2.5
    assert score.percentile([5], 95) == 5
    assert score.percentile([10, 20], 0) == 10 and score.percentile([10, 20], 100) == 20


# ------------------------------------------------------------------ files


def test_score_dir_joins_by_claim_index_writes_files_and_takes_the_last_record(tmp_path):
    for r in main_records():
        append_record(tmp_path / "single.jsonl", r)
    append_record(tmp_path / "single.jsonl", rec(3, R))  # a rerun of claim 3: now right
    append_record(tmp_path / "full.jsonl", rec(1, R).model_copy(update={"system": "full"}))
    metrics = score.score_dir(tmp_path, GOLD)
    assert set(metrics) == {"full", "single"}  # systems with no file are skipped
    assert metrics["single"]["accuracy"] == pytest.approx(5 / 8)
    assert json.loads((tmp_path / "metrics.json").read_text())["single"]["n"] == 8
    md = (tmp_path / "metrics.md").read_text()
    assert "| single | 8 | 0.625 |" in md and "Confusion matrix" in md
    assert all(lab in md for lab in LABELS)


def test_records_hold_no_gold_so_the_score_needs_the_join(tmp_path):
    append_record(tmp_path / "single.jsonl", rec(1, R))
    text = (tmp_path / "single.jsonl").read_text()
    assert "gold" not in text and "justification" not in text


def _write_run(path, records):
    for r in records:
        append_record(path / f"{r.system}.jsonl", r)


def test_exclude_run_drops_the_claims_of_the_other_run_and_writes_separate_files(tmp_path):
    run, other = tmp_path / "main", tmp_path / "tuning"
    run.mkdir()
    other.mkdir()
    _write_run(run, main_records() + [rec(1, R, repeat=1)])
    # the excluded run has claims 3 and 4 (in two different system files)
    append_record(other / "single.jsonl", rec(3, R))
    append_record(other / "full.jsonl", rec(4, R).model_copy(update={"system": "full"}))
    assert score.excluded_claims(other) == {3, 4}

    default = score.score_dir(run, GOLD)
    default_files = {f: (run / f).read_text() for f in ("metrics.json", "metrics.md")}
    excl = score.score_dir(run, GOLD, exclude_dir=other)

    assert default["single"]["n"] == 8 and excl["single"]["n"] == 6
    # kept claims 1,2,5,6,7,8: preds R,R,S,R,N,R vs gold R,R,S,S,N,C -> 4 right
    assert excl["single"]["accuracy"] == pytest.approx(4 / 6)
    assert excl["single"]["repeat_agreement"]["n_claims"] == 1  # claim 1's repeat is kept
    assert (run / "metrics_excl_tuning.json").exists() and (run / "metrics_excl_tuning.md").exists()
    assert json.loads((run / "metrics_excl_tuning.json").read_text())["single"]["n"] == 6
    # the normal files are untouched by the excluded scoring
    assert {f: (run / f).read_text() for f in default_files} == default_files


def test_exclude_run_drops_every_pass_of_an_excluded_claim(tmp_path):
    run, other = tmp_path / "main", tmp_path / "tuning"
    run.mkdir()
    other.mkdir()
    _write_run(run, [rec(1, R), rec(1, R, repeat=1), rec(2, R)])
    append_record(other / "single.jsonl", rec(1, R))
    excl = score.score_dir(run, GOLD, exclude_dir=other)
    assert excl["single"]["n"] == 1 and excl["single"]["repeat_agreement"] is None


def test_default_scoring_is_unchanged_without_exclude(tmp_path):
    _write_run(tmp_path, main_records())
    score.score_dir(tmp_path, GOLD)
    assert sorted(p.name for p in tmp_path.glob("metrics*")) == ["metrics.json", "metrics.md"]


def test_cli_exclude_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(score, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(score, "load_averitec", lambda: [
        type("It", (), {"ks_claim_id": k, "gold": type("G", (), {"label": g})()})()
        for k, g in GOLD.items()])
    (tmp_path / "main").mkdir()
    (tmp_path / "tune").mkdir()
    _write_run(tmp_path / "main", main_records())
    append_record(tmp_path / "tune" / "single.jsonl", rec(1, R))
    score.main(["--run-name", "main", "--exclude-run", "tune"])
    assert (tmp_path / "main" / "metrics_excl_tune.md").exists()
    assert not (tmp_path / "main" / "metrics.md").exists()
    assert "metrics_excl_tune.json" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        score.main(["--run-name", "main", "--exclude-run", "missing"])


# ------------------------------------------------------------------ single_forced, paired


def as_system(records, system):
    return [r.model_copy(update={"system": system}) for r in records]


def test_paired_bootstrap_of_identical_systems_is_zero():
    gold, pred = [GOLD[k] for k in GOLD], PRED
    p = score.paired_bootstrap(gold, pred, pred, samples=200)
    assert p["accuracy"]["diff"] == 0 and p["accuracy"]["ci95"] == [0, 0]
    assert p["macro_f1"]["ci95"] == [0, 0] and p["accuracy"]["share_diff_le_0"] == 1


def test_paired_bootstrap_difference_and_seed():
    gold = [GOLD[k] for k in GOLD]
    p = score.paired_bootstrap(gold, gold, PRED, samples=300)
    assert p["accuracy"]["a"] == 1 and p["accuracy"]["diff"] == pytest.approx(1 - 4 / 8)
    lo, hi = p["accuracy"]["ci95"]
    assert 0 < lo <= p["accuracy"]["diff"] <= hi <= 1 and p["accuracy"]["share_diff_le_0"] < 0.05
    assert score.paired_bootstrap(gold, gold, PRED, samples=300) == p  # fixed seed


def test_score_dir_includes_single_forced_and_writes_the_paired_comparisons(tmp_path):
    _write_run(tmp_path, main_records())
    better = [rec(k, GOLD[k]) for k in GOLD]  # always right
    _write_run(tmp_path, as_system(better, "single_forced"))
    _write_run(tmp_path, as_system(main_records()[:6], "full"))
    metrics = score.score_dir(tmp_path, GOLD)
    assert metrics["single_forced"]["accuracy"] == 1
    pairs = json.loads((tmp_path / "paired_bootstrap.json").read_text())
    assert list(pairs) == ["single_forced - single", "full - single_forced", "full - single"]
    assert pairs["single_forced - single"]["n"] == 8 and pairs["full - single"]["n"] == 6
    assert pairs["single_forced - single"]["accuracy"]["diff"] == pytest.approx(0.5)
    assert pairs["full - single_forced"]["accuracy"]["diff"] < 0
    md = (tmp_path / "metrics.md").read_text()
    assert "| single_forced | 8 | 1.000 |" in md and "Paired bootstrap" in md


def test_paired_bootstrap_uses_5000_resamples_and_the_ci_keeps_1000():
    import inspect
    assert (score.PAIRED_SAMPLES, score.SEED, score.BOOTSTRAP_SAMPLES) == (5000, 0, 1000)
    for fn in (score.paired_bootstrap, score.paired_comparisons):
        assert inspect.signature(fn).parameters["samples"].default == 5000
    assert inspect.signature(score.bootstrap_ci).parameters["samples"].default == 1000
    gold = [GOLD[k] for k in GOLD]
    assert score.paired_bootstrap(gold, gold, PRED) == \
        score.paired_bootstrap(gold, gold, PRED, samples=5000, seed=0)


def test_no_pairs_no_paired_file(tmp_path):
    _write_run(tmp_path, main_records())
    score.score_dir(tmp_path, GOLD)
    assert not (tmp_path / "paired_bootstrap.json").exists()
    assert "Paired bootstrap" not in (tmp_path / "metrics.md").read_text()
