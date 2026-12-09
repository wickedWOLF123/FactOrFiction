"""VeriTaS loader and the speech-to-text check's scoring. Offline: made-up rows, no media."""

import json
import sys
from datetime import date
from pathlib import Path

import pytest

from src.eval import datasets, veritas

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import stt_check  # noqa: E402


def row(cid, score, kinds=("video",), tags=(), day="2024-05-06T07:08:09"):
    return {
        "claim_id": cid, "text": f"Claim {cid}.", "date": day, "review_date": "2024-05-09",
        "claimants": ["ZZGOLD-CLAIMANT"],
        "media": [{"id": cid * 10 + k, "type": t, "reference": f"<{t}:{cid * 10 + k}>",
                   "file_name": f"{cid * 10 + k}.{'mp4' if t == 'video' else 'jpg'}"}
                  for k, t in enumerate(kinds)],
        "reviews": [{"url": f"https://checker.example/2024/c{cid}"}],
        "verdict": None if score is None else {
            "integrity": {"score": score, "label": "ZZGOLD-LABEL"},
            "veracity": None,
            "media_verdicts": [{"authenticity": {"score": 0.8, "tags": list(tags)}}]},
    }


def test_label_rule_follows_the_integrity_score():
    assert veritas.label_of(0.92) == "Supported" and veritas.label_of(1 / 3) == "Supported"
    assert veritas.label_of(-0.7) == "Refuted" and veritas.label_of(-1 / 3) == "Refuted"
    assert veritas.label_of(0.1) == "Not Enough Evidence" and veritas.label_of(None) is None


def test_item_keeps_gold_out_of_the_post(tmp_path):
    (tmp_path / "claims.json").write_text(json.dumps([row(7, -0.9, tags=["Manipulated"])]))
    subset = veritas.save_subset([7], veritas.load_rows(tmp_path), note="t",
                                 path=tmp_path / "s.json")
    (item,) = veritas.load_veritas(subset, tmp_path)
    assert item.ks_claim_id == 7 and item.gold.label == "Refuted"
    assert item.post.claim_date == date(2024, 5, 6)
    assert item.post.media[0].kind == "video" and item.post.media[0].path.endswith("videos/70.mp4")
    assert item.gold.authenticity_tags == ["Manipulated"]
    for marker in ("ZZGOLD", "checker.example", "Refuted", "Manipulated"):
        assert marker not in item.post.model_dump_json()
    assert veritas.missing_media([item]) == [7]
    assert veritas.fact_check_sites(tmp_path)[0] == "checker.example"
    with pytest.raises(ValueError):
        veritas.to_item(row(8, None))


def test_subset_is_half_and_half_and_skips_what_the_media_agent_cannot_take():
    rows = {i: row(i, 0.9 if i % 2 else -0.9) for i in range(1, 21)}
    rows[30] = row(30, 0.9, kinds=("video", "video"))  # over the 1-video limit
    rows[31] = row(31, None)  # no rating
    rows[32] = row(32, 0.9, day=None)  # no date
    rows[33] = row(33, 0.9, kinds=("image",))  # no video
    ids = veritas.balanced_subset(rows, 8, seed=0)
    assert ids == veritas.balanced_subset(rows, 8, seed=0) == sorted(ids) and len(ids) == 8
    assert not set(ids) & {30, 31, 32, 33}
    assert sum(i % 2 for i in ids) == 4
    assert veritas.balanced_subset(rows, 4, kind="image") == [33]


def test_veritas_is_a_live_search_dataset():
    assert datasets.DATASETS["veritas"].live_search


def test_word_error_rate():
    assert stt_check.words("The U.S. said: 'Okay', twenty-one!") == [
        "the", "u", "s", "said", "okay", "twenty", "one"]
    assert stt_check.wer("you will own nothing", "You will own nothing.") == 0
    assert stt_check.wer("you will own nothing", "you will own something") == 0.25
    assert stt_check.wer("a b c d", "a c d e f") == 0.75  # 1 deletion + 2 insertions
    assert stt_check.wer("", "anything") is None
