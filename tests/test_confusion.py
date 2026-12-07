"""Offline tests for the confusion-matrix report, on a tiny hand-checked example."""

import csv
from types import SimpleNamespace

import pytest

from src.eval import confusion
from src.eval.records import ResultRecord, append_record

S, R = "Supported", "Refuted"
C, N = "Conflicting Evidence/Cherrypicking", "Not Enough Evidence"

# claim:     1  2  3  4  5  6  7  8
GOLD = dict(zip(range(1, 9), [R, R, R, S, S, S, N, C], strict=True))
FULL = [R, R, N, R, S, S, N, R]
SINGLE = [R, S, N, S, S, R, N, C]


def rec(system, ks, label, repeat=0):
    return ResultRecord(
        run_name="t", system=system, repeat=repeat, ks_claim_id=ks, post_id=f"p{ks}",
        claim_id=f"c{ks}", label=label, confidence=50, decided_by="llm", evidence_ids=[],
        evidence=[], stop_reason="max_rounds")


def by_system():
    return {
        "full": [rec("full", k, FULL[k - 1]) for k in GOLD] + [rec("full", 1, S, repeat=1)],
        "single": [rec("single", k, SINGLE[k - 1]) for k in GOLD],
    }


def test_four_label_matrix_and_per_label():
    out = confusion.analyse(by_system(), GOLD)["full"]
    assert out["n"] == 8  # the repeat-1 record is ignored
    m = out["matrix"]
    assert m[R] == {S: 0, R: 2, C: 0, N: 1}
    assert m[S] == {S: 2, R: 1, C: 0, N: 0}
    assert m[N] == {S: 0, R: 0, C: 0, N: 1}
    assert m[C] == {S: 0, R: 1, C: 0, N: 0}
    r = out["per_label"][R]  # predicted R: claims 1, 2, 4, 8
    assert (r["predicted"], r["gold"], r["tp"], r["fp"], r["fn"]) == (4, 3, 2, 2, 1)
    assert r["precision"] == pytest.approx(0.5)
    assert r["recall"] == pytest.approx(2 / 3)
    assert r["f1"] == pytest.approx(4 / 7)
    c = out["per_label"][C]  # never predicted: zero division counts as 0
    assert (c["predicted"], c["gold"], c["tp"], c["fp"], c["fn"]) == (0, 1, 0, 0, 1)
    assert c["precision"] == c["recall"] == c["f1"] == 0.0


def test_binary_view():
    b = confusion.analyse(by_system(), GOLD)["full"]["binary"]
    # gold Refuted: 1, 2, 3 -> flagged 1, 2; missed 3. Not false: 4..8 -> flagged 4 and 8.
    assert (b["tp"], b["fp"], b["fn"], b["tn"]) == (2, 2, 1, 3)
    assert b["fp_rate"] == pytest.approx(2 / 5)
    assert b["fn_rate"] == pytest.approx(1 / 3)
    assert b["precision"] == pytest.approx(0.5)
    assert b["recall"] == pytest.approx(2 / 3)
    assert b["true_called_false"] == 1  # claim 4 only (claim 8 is gold Conflicting)

    s = confusion.analyse(by_system(), GOLD)["single"]["binary"]
    # flagged: claims 1 and 6; gold Refuted: 1, 2, 3
    assert (s["tp"], s["fp"], s["fn"], s["tn"]) == (1, 1, 2, 4)
    assert s["true_called_false"] == 1  # claim 6


def test_keep_drops_claims():
    out = confusion.analyse(by_system(), GOLD, keep={1, 2, 3, 4})["full"]
    assert out["n"] == 4
    assert (out["binary"]["tp"], out["binary"]["fp"], out["binary"]["fn"],
            out["binary"]["tn"]) == (2, 1, 1, 0)


def test_disagreements_and_csv(tmp_path):
    items = {k: SimpleNamespace(post=SimpleNamespace(text=f"claim {k}"),
                                gold=SimpleNamespace(label=g)) for k, g in GOLD.items()}
    rows = confusion.disagreements(by_system(), items)
    assert [r["ks_claim_id"] for r in rows] == [2, 4, 6, 8]
    assert rows[0] == {"ks_claim_id": 2, "claim": "claim 2", "gold": R, "full": R, "single": S}
    path = tmp_path / "e.csv"
    confusion.write_errors_csv(rows, path)
    with path.open(newline="") as f:
        read = list(csv.DictReader(f))
    assert list(read[0]) == ["ks_claim_id", "claim", "gold", "full", "single"]
    assert len(read) == 4


def test_markdown_has_both_views():
    md = confusion.to_markdown(confusion.analyse(by_system(), GOLD), "All claims")
    assert "### full (n=8)" in md and "### single (n=8)" in md
    assert "| full | 8 | 2 | 2 | 1 | 3 | 0.400 | 0.333 | 0.500 | 0.667 | 1 |" in md


def test_heatmaps(tmp_path):
    pytest.importorskip("matplotlib")
    paths = confusion.write_heatmaps(confusion.analyse(by_system(), GOLD), tmp_path)
    assert [p.name for p in paths] == ["heatmap_full.png", "heatmap_single.png"]
    assert all(p.stat().st_size > 0 for p in paths)


def with_forced():
    return by_system() | {"single_forced": [rec("single_forced", k, GOLD[k]) for k in GOLD]}


def test_single_forced_gets_its_own_table():
    results = confusion.analyse(with_forced(), GOLD)
    assert results["single_forced"]["matrix"][R][R] == 3
    assert results["single_forced"]["binary"]["fp"] == 0
    assert "### single_forced (n=8)" in confusion.to_markdown(results, "All claims")


def test_single_forced_gets_its_own_heatmap(tmp_path):
    pytest.importorskip("matplotlib")
    systems = with_forced()
    paths = confusion.write_heatmaps(confusion.analyse(systems, GOLD), tmp_path)
    assert [p.name for p in paths] == ["heatmap_full.png", "heatmap_single.png",
                                       "heatmap_single_forced.png"]

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    for recs in systems.values():
        for r in recs:
            append_record(run_dir / f"{r.system}.jsonl", r)
    items = [SimpleNamespace(ks_claim_id=k, gold=SimpleNamespace(label=g),
                             post=SimpleNamespace(text=f"claim {k}")) for k, g in GOLD.items()]
    out = confusion.run(run_dir, items)
    assert "single_forced" in out["all"]
    assert (run_dir / "confusion" / "heatmap_single_forced.png").exists()
