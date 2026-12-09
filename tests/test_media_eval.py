"""Offline tests for the media datasets (AVerImaTeC, ClaimReview2024+): loaders, subsets, the
runner's dataset option and media step, and the scorer's extra sections. Tiny made-up data, a
fake model and a fake search: no real dataset, no real model."""

import json
from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import pytest
from test_eval_runner import make_items, world  # noqa: F401  (world is a fixture)

from src import llm
from src.eval import averimatec, claimreview, confusion, datasets, runner, score
from src.eval.records import DATASET_FIELDS, ResultRecord, append_record, load_records
from src.schemas import ImageReading, MediaItem, Post, SearchResult
from src.tools import guard

R, S, N, C = "Refuted", "Supported", "Not Enough Evidence", "Conflicting Evidence/Cherrypicking"
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
GOLD_TEXT = "ZZGOLD-JUSTIFICATION-ZZ"
IMAGE_TEXT = "ZZ-TEXT-IN-THE-IMAGE-ZZ"


# ------------------------------------------------------------------ AVerImaTeC loader


def averimatec_row(k, label, n_images=1, day="2023-07-04"):
    return {
        "claim_text": f"Photo shows event {k}.", "date": day, "label": label,
        "claim_images": [f"abc{k}#CLAIM#{j}.jpg" for j in range(n_images)],
        "article": f"https://web.archive.org/web/2023/https://www.factsite{k % 2}.example/a{k}",
        "justification": GOLD_TEXT, "questions": [{"question": "ZZGOLD-QUESTION-ZZ"}],
        "location": "", "metadata": {"speaker": "ZZGOLD-SPEAKER-ZZ"},
    }


@pytest.fixture
def averimatec_dir(tmp_path):
    val = [averimatec_row(k, lab) for k, lab in enumerate([R] * 6 + [S, N])]
    train = [averimatec_row(100 + k, lab) for k, lab in enumerate([R] * 6 + [S, S, N, N, C])]
    train.append(averimatec_row(200, C, n_images=3))  # too many images: never picked
    train.append(averimatec_row(201, S, day=""))  # no date: never picked
    d = tmp_path / "averimatec"
    (d / "images").mkdir(parents=True)
    (d / "val.json").write_text(json.dumps(val))
    (d / "train.json").write_text(json.dumps(train))
    return d


def test_averimatec_subset_is_balanced_deterministic_and_skips_unusable_claims(averimatec_dir):
    rows = {s: averimatec.load_split(s, averimatec_dir) for s in averimatec.SPLITS}
    ids = averimatec.balanced_subset(rows, 8, seed=0)
    assert ids == averimatec.balanced_subset(rows, 8, seed=0) == sorted(ids) and len(ids) == 8
    labels = [rows[s][i]["label"] for cid in ids for s, i in [averimatec.split_of(cid)]]
    # 2 per label; Conflicting has only 1 usable claim, so Refuted (the largest) gets 1 more
    assert {lab: labels.count(lab) for lab in (S, N, C, R)} == {S: 2, N: 2, C: 1, R: 3}
    assert 1000 + 11 not in ids and 1000 + 12 not in ids  # 3 images / no date
    other = averimatec.balanced_subset(rows, 8, seed=0, exclude={ids[0]})
    assert ids[0] not in other and len(other) == 8


def test_averimatec_item_keeps_gold_out_of_the_post(averimatec_dir, tmp_path):
    rows = {s: averimatec.load_split(s, averimatec_dir) for s in averimatec.SPLITS}
    subset = tmp_path / "subset.json"
    averimatec.save_subset([6, 1010], rows, seed=0, max_images=2, skipped=[3], path=subset)
    saved = json.loads(subset.read_text())
    assert saved["ids"] == [6, 1010] and saved["skipped_unreadable_image"] == [3]
    assert saved["label_counts"] == {S: 1, C: 1}

    val_item, train_item = averimatec.load_averimatec(subset, averimatec_dir)
    assert (val_item.ks_claim_id, val_item.split, val_item.index) == (6, "val", 6)
    assert (train_item.ks_claim_id, train_item.split, train_item.index) == (1010, "train", 10)
    post = val_item.post
    assert post.text == "Photo shows event 6." and post.claim_date == date(2023, 7, 4)
    assert post.source == "averimatec" and post.ks_claim_id is None
    assert [m.kind for m in post.media] == ["image"]
    assert post.media[0].path.endswith("images/abc6_CLAIM_0.jpg")  # '#' replaced
    dumped = post.model_dump_json()
    for marker in (GOLD_TEXT, "ZZGOLD", "factsite", S):
        assert marker not in dumped
    assert val_item.gold.label == S and val_item.gold.justification == GOLD_TEXT

    assert averimatec.missing_images([val_item]) == [6]
    (averimatec_dir / "images" / "abc6_CLAIM_0.jpg").write_bytes(PNG)
    assert averimatec.missing_images([val_item]) == []


def test_averimatec_blocked_sites_are_the_fact_checkers_and_the_archives(averimatec_dir):
    sites = averimatec.fact_check_sites(averimatec_dir)
    assert {"factsite0.example", "factsite1.example", "archive.org"} <= set(sites)
    assert guard.is_blocked("https://www.factsite1.example/a3", sites)
    assert guard.is_blocked("https://web.archive.org/web/2023/https://x.example/a", sites)
    assert not guard.is_blocked("https://news.example/a", sites)


def test_a_news_site_is_blocked_only_in_its_fact_check_section():
    entry = averimatec.blocked_entry
    assert entry("usatoday.example", ["story/news/factcheck/2023/a", "story/news/factcheck/2022/b"]
                 ) == "usatoday.example/story/news/factcheck"
    assert entry("weekly.example", ["fact-check-did-x-123", "fact-check-is-y-456"]
                 ) == "weekly.example/fact-check"
    assert entry("tv.example", ["article/news/verify/a-claim/1"]
                 ) == "tv.example/article/news/verify"
    assert entry("blog.example", ["a-long-title-about-a-train-driver-fact-check"]
                 ) == "blog.example"
    assert entry("checker.example", ["2023/06/a", "2023/07/b"]) == "checker.example"
    assert entry("checker.example", ["a-story"]) == "checker.example"
    sites = [entry("usatoday.example", ["story/news/factcheck/2023/a"])]
    assert guard.is_blocked("https://www.usatoday.example/story/news/factcheck/2024/z", sites)
    assert not guard.is_blocked("https://www.usatoday.example/story/news/world/2024/z", sites)


# ------------------------------------------------------------------ ClaimReview2024+ loader


def claimreview_rows():
    rows = []
    labels = ["refuted", "supported", "misleading", "not enough information"]
    for k in range(16):
        rows.append({"text": f"Claim {k}.", "label": labels[k % 4], "author": "ZZGOLD-AUTHOR-ZZ",
                     "date": "2024-02-03T00:00:00Z",
                     "image": f"imgs/{k}.png" if k < 8 else None,
                     "review": [{"publisher": {"site": "tv.example"},
                                 "url": f"https://www.tv.example/article/news/verify/c{k}/1"}]})
    rows.append({"text": "No date.", "label": "refuted", "date": None, "image": []})
    rows.append({"text": "Odd label.", "label": "satire", "date": "2024-02-03T00:00:00Z",
                 "image": []})
    return rows


def test_claimreview_label_map_and_dates():
    assert claimreview.map_label("misleading") == C
    assert claimreview.map_label(" Not Enough Information ") == N
    assert claimreview.map_label("supported") == S and claimreview.map_label("refuted") == R
    assert claimreview.map_label("satire") is None and claimreview.map_label(None) is None
    assert set(claimreview.LABEL_MAP.values()) == {R, S, N, C}
    assert claimreview.parse_date("2024-02-03T10:20:30Z") == date(2024, 2, 3)
    assert claimreview.parse_date("2024-02-03") == date(2024, 2, 3)
    assert claimreview.parse_date("") is None and claimreview.parse_date("soon") is None


def test_claimreview_subset_has_image_and_text_claims_spread_over_labels():
    rows = claimreview_rows()
    ids = claimreview.balanced_subset(rows, n_image=4, n_text=4, seed=0)
    assert ids == claimreview.balanced_subset(rows, 4, 4, 0) == sorted(ids) and len(ids) == 8
    assert sum(i < 8 for i in ids) == 4 and 16 not in ids and 17 not in ids
    for group in ([i for i in ids if i < 8], [i for i in ids if i >= 8]):
        assert sorted(claimreview.map_label(rows[i]["label"]) for i in group) == sorted(
            [R, S, C, N])
    assert len(claimreview.balanced_subset(rows, 20, 20, 0)) == 16  # all there is


def test_claimreview_item_maps_the_label_and_keeps_gold_out_of_the_post(tmp_path):
    rows = claimreview_rows()
    data = tmp_path / "claimreview2024"
    (data / "imgs").mkdir(parents=True)
    (data / "imgs" / "2.png").write_bytes(PNG)
    (data / "test.json").write_text(json.dumps(rows))
    subset = tmp_path / "subset.json"
    claimreview.save_subset([2, 9], rows, seed=0, skipped=[], path=subset)
    saved = json.loads(subset.read_text())
    assert saved["n_with_image"] == 1 and saved["n_text_only"] == 1
    assert saved["original_label_counts"] == {"misleading": 1, "supported": 1}

    with_image, text_only = claimreview.load_claimreview(subset, data)
    assert with_image.gold.label == C and with_image.gold.original_label == "misleading"
    assert with_image.post.claim_date == date(2024, 2, 3) and with_image.ks_claim_id == 2
    assert with_image.post.media[0].path.endswith("claimreview2024/imgs/2.png")
    assert with_image.post.media[0].mime == "image/png"
    assert text_only.post.media == [] and text_only.gold.label == S
    for marker in ("ZZGOLD", "misleading", C, "tv.example"):
        assert marker not in with_image.post.model_dump_json()
    assert with_image.gold.review_urls == ["https://www.tv.example/article/news/verify/c2/1"]
    assert claimreview.fact_check_sites(data)[0] == "tv.example/article/news/verify"
    assert claimreview.missing_images([with_image, text_only]) == []
    with pytest.raises(ValueError):
        claimreview.to_item(17, rows[17], data)


# ------------------------------------------------------------------ the runner


@pytest.fixture
def media_world(world, monkeypatch, tmp_path):  # noqa: F811
    """`world` plus a model that reads images, and a run config for a live-search dataset.
    `w.seen` lists every model call as it was really sent (input may be a content list)."""
    w, inner = world, llm.get_client().responses.parse
    w.seen = []

    def parse(**kw):
        w.seen.append(kw)
        if kw["text_format"] is ImageReading:
            parsed = ImageReading(visible_text=IMAGE_TEXT, description="A crowd in a street.")
            return SimpleNamespace(id="r", status="completed", output_parsed=parsed,
                                   usage=SimpleNamespace(input_tokens=1000, output_tokens=200))
        if isinstance(kw["input"], list):  # the single agent's image call: flatten for the fake
            kw = {**kw, "input": "\n".join(part["text"] for msg in kw["input"]
                                           for part in msg["content"]
                                           if part["type"] == "input_text")}
        return inner(**kw)

    monkeypatch.setattr(llm, "get_client",
                        lambda: SimpleNamespace(responses=SimpleNamespace(parse=parse)))
    image = tmp_path / "photo.png"
    image.write_bytes(PNG)
    w.image = MediaItem(kind="image", path=str(image), mime="image/png")
    w.cfg = replace(w.cfg, dataset="averimatec", live_search=True)
    return w


def media_item(w, cid=7, with_image=True):
    (item,) = make_items(1, [cid])
    post = Post(post_id=f"averimatec-val-{cid}", text=f"Photo shows event {cid}.",
                claim_date=date(2023, 7, 4), source="averimatec",
                media=[w.image] if with_image else [])
    return item.model_copy(update={"post": post})


def image_calls(w):
    return [kw for kw in w.seen if kw["text_format"] is ImageReading]


def sent_text(kw):
    return json.dumps(kw["input"]) if isinstance(kw["input"], list) else kw["input"]


@pytest.mark.parametrize("system", ["full", "no_skeptic"])
def test_full_and_no_skeptic_get_the_media_text_on_the_claim(media_world, system):
    w = media_world
    rec = runner.SYSTEMS[system](media_item(w), w.cfg)
    assert rec.error is None and rec.label == R
    assert len(image_calls(w)) == 1
    others = [kw for kw in w.seen if kw["text_format"] is not ImageReading]
    assert others and all(IMAGE_TEXT in sent_text(kw) for kw in others
                          if "Photo shows event 7." in sent_text(kw))
    assert any("<image_text>" in sent_text(kw) for kw in others)
    assert not any("input_image" in sent_text(kw) for kw in others)  # only the Media Agent
    # media cost: inside the claim's totals and in its own field
    assert rec.media_tokens == 1200 and rec.total_tokens > 1200 and rec.media_failed == 0
    assert rec.media_seconds is not None and rec.n_media == 1 and rec.dataset == "averimatec"


def test_full_no_media_never_reads_the_image(media_world):
    w = media_world
    rec = runner.SYSTEMS["full_no_media"](media_item(w), w.cfg)
    assert rec.error is None and rec.system == "full_no_media"
    assert image_calls(w) == [] and not any(IMAGE_TEXT in sent_text(kw) for kw in w.seen)
    assert not any("input_image" in sent_text(kw) for kw in w.seen)
    assert rec.media_tokens is None and rec.n_media == 1
    assert rec.trace_path == "traces/full_no_media_7_r0.jsonl"


@pytest.mark.parametrize("system", ["single", "majority"])
def test_single_and_majority_get_the_image_itself_not_the_media_agents_notes(media_world,
                                                                             system):
    w = media_world
    rec = runner.SYSTEMS[system](media_item(w), w.cfg)
    assert rec.error is None
    assert image_calls(w) == [] and not any(IMAGE_TEXT in sent_text(kw) for kw in w.seen)
    assert any("input_image" in sent_text(kw) for kw in w.seen)
    assert rec.media_tokens is None and rec.n_media == 1


def test_a_text_only_claim_of_a_media_dataset_makes_no_media_call(media_world):
    w = media_world
    for system in ("full", "single"):
        rec = runner.SYSTEMS[system](media_item(w, with_image=False), w.cfg)
        assert rec.error is None and rec.n_media == 0 and rec.media_tokens is None
    assert image_calls(w) == [] and not any("input_image" in sent_text(kw) for kw in w.seen)


def test_an_unreadable_image_is_counted_and_the_run_goes_on(media_world):
    w = media_world
    item = media_item(w)
    bad = item.post.model_copy(update={"media": [
        MediaItem(kind="image", path=str(w.image.path) + ".missing", mime="image/png")]})
    rec = runner.SYSTEMS["full"](item.model_copy(update={"post": bad}), w.cfg)
    assert rec.error is None and rec.media_failed == 1 and rec.label == R
    assert not any("<image_text>" in sent_text(kw) for kw in w.seen)


def test_the_media_cache_reads_each_file_once_per_pass(media_world):
    w = media_world
    runner.SYSTEMS["full"](media_item(w, 7), w.cfg)
    runner.SYSTEMS["full"](media_item(w, 8), w.cfg)  # same file, same pass
    assert len(image_calls(w)) == 1
    runner.SYSTEMS["full"](media_item(w, 7), replace(w.cfg, repeat=1, media_cache={}))
    assert len(image_calls(w)) == 2


def test_live_search_is_on_and_the_record_counts_backends_and_guard_drops(media_world,
                                                                          monkeypatch):
    w = media_world

    def backend(query, c, n):
        return [SearchResult(url=f"https://{query}.example.com/a", content="A page. More.",
                             source_tool="web_search", backend="fake", query=query),
                SearchResult(url=f"https://factsite.example/{query}", content="The verdict.",
                             source_tool="web_search", backend="fake", query=query),
                SearchResult(url=f"https://late.example/{query}", content="Later news.",
                             published_date=date(2024, 1, 1), source_tool="web_search",
                             backend="fake", query=query)]

    monkeypatch.setitem(guard.BACKENDS, "web_search", backend)
    monkeypatch.setitem(datasets.DATASETS, "averimatec", datasets.Dataset(
        "averimatec", "t", True, lambda: [media_item(w)], lambda: ["factsite.example"]))
    cfg, items = runner.dataset_config(
        runner.RunConfig(run_name="t", out_dir=w.cfg.out_dir), "averimatec")
    assert cfg.live_search and cfg.dataset == "averimatec"
    assert cfg.budgets.guard.extra_blocked_sites == ["factsite.example"]
    assert cfg.budgets.tools.allowed_search_tools == ["web_search"]

    rec = runner.SYSTEMS["single"](items[0], cfg)
    import os
    assert os.environ["LOCAL_SEARCH"] == "false"
    assert rec.searches > 0 and rec.search_backends == {"fake": rec.searches}  # no fetches
    assert rec.guard_dropped["fact_check_site"] == rec.searches
    assert rec.guard_dropped["after_claim_date"] == rec.searches
    assert not any("factsite.example" in e.url or "late.example" in e.url for e in rec.evidence)


def test_averitec_records_and_manifest_are_unchanged(world, tmp_path):  # noqa: F811
    (item,) = make_items(1, [7])
    rec = runner.SYSTEMS["full"](item, world.cfg)
    assert all(getattr(rec, name) is None for name in DATASET_FIELDS)
    path = tmp_path / "full.jsonl"
    append_record(path, rec)
    line = json.loads(path.read_text())
    assert not set(DATASET_FIELDS) & set(line)
    assert load_records(path)[("full", 7, 0)] == rec
    import os
    assert os.environ["LOCAL_SEARCH"] == "true"
    manifest = runner.write_manifest(world.cfg, [item], [], {"system": "full"})
    assert "dataset" not in manifest and "search" not in manifest


def test_cli_dataset_option_writes_the_dataset_into_the_manifest_and_the_score_uses_it(
        media_world, monkeypatch, tmp_path, capsys):
    w = media_world
    items = [media_item(w, cid) for cid in (3, 5, 9)]
    gold_labels = {3: R, 5: S, 9: R}
    items = [it.model_copy(update={"gold": it.gold.model_copy(
        update={"label": gold_labels[it.ks_claim_id]})}) for it in items]
    monkeypatch.setitem(datasets.DATASETS, "averimatec", datasets.Dataset(
        "averimatec", "t", True, lambda: items, list))
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(score, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(confusion, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(score, "load_averitec", lambda: pytest.fail("wrong gold"))

    for system in ("full", "full_no_media", "single"):
        runner.main(["--system", system, "--dataset", "averimatec", "--run-name", "m",
                     "--limit", "2"])
    out = tmp_path / "runs" / "m"
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["dataset"] == "averimatec" and manifest["search"].startswith("live")
    assert datasets.dataset_of_run(out) == "averimatec"
    assert sorted(k[1] for k in load_records(out / "full_no_media.jsonl")) == [3, 5]
    with pytest.raises(SystemExit):  # a run folder holds one dataset
        runner.main(["--system", "single", "--dataset", "claimreview", "--run-name", "m"])

    score.main(["--run-name", "m"])
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["full"]["n"] == 2 and metrics["full"]["accuracy"] == 0.5  # all say Refuted
    assert metrics["full"]["media"]["n_read_by_media_agent"] == 2
    # both claims carry the same file: the second read comes from the pass's cache (0 tokens)
    assert metrics["full"]["media"]["tokens"]["mean"] == 600
    assert metrics["single"]["media"]["n_read_by_media_agent"] == 0
    assert metrics["media_effect"]["n_claims"] == 2
    md = (out / "metrics.md").read_text()
    assert "### Media and live search" in md and "What the media text adds" in md
    assert "| full_no_media |" in md

    try:
        confusion.main(["--run-name", "m"])
    except SystemExit as exc:  # no matplotlib: the tables are written anyway
        assert "no heatmaps" in str(exc)
    table = (out / "confusion" / "confusion.md").read_text()
    assert "### full_no_media (n=2)" in table


# ------------------------------------------------------------------ the scorer


def scored_record(system, cid, label, **extra):
    return ResultRecord(run_name="t", system=system, ks_claim_id=cid, post_id=f"p{cid}",
                        claim_id=f"c{cid}", label=label, confidence=50, decided_by="llm",
                        evidence_ids=[], evidence=[], stop_reason="max_rounds",
                        dataset="averimatec", n_media=1, **extra)


def test_media_effect_compares_full_with_and_without_the_media_text():
    gold = {1: R, 2: S, 3: N, 4: C}
    by_system = {
        "full": [scored_record("full", 1, R), scored_record("full", 2, S),
                 scored_record("full", 3, R), scored_record("full", 4, R)],
        "full_no_media": [scored_record("full_no_media", 1, N),
                          scored_record("full_no_media", 2, S),
                          scored_record("full_no_media", 3, N),
                          scored_record("full_no_media", 5, R)],  # 5: not run by full
    }
    effect = score.media_effect(by_system, gold)
    assert effect["n_claims"] == 3
    assert effect["accuracy_with_media"] == pytest.approx(2 / 3)
    assert effect["accuracy_without_media"] == pytest.approx(2 / 3)
    assert (effect["label_changed"], effect["fixed_by_media"], effect["broken_by_media"]) == (
        2, 1, 1)
    assert [c["ks_claim_id"] for c in effect["claims"]] == [1, 3]
    assert score.media_effect({"full": by_system["full"]}, gold) is None


def test_search_and_media_sections_only_for_the_other_datasets():
    gold = {1: R, 2: S}
    recs = [scored_record("full", 1, R, media_tokens=1000, media_seconds=3.0, media_failed=0,
                          search_backends={"tavily": 6, "wikipedia": 2},
                          guard_dropped={"fact_check_site": 3, "duplicate": 1}),
            scored_record("full", 2, R, media_tokens=2000, media_seconds=5.0, media_failed=1,
                          search_backends={"tavily": 8},
                          guard_dropped={"after_claim_date": 2})]
    m = score.score_system(recs, gold)
    assert m["media"]["tokens"]["mean"] == 1500 and m["media"]["files_failed"] == 1
    assert m["search"]["backends"] == {"tavily": 14, "wikipedia": 2}
    assert m["search"]["dropped"] == {"fact_check_site": 3, "duplicate": 1, "after_claim_date": 2}
    assert m["search"]["claims_with_fact_check_site_dropped"] == 1
    md = score.to_markdown({"full": m})
    assert "tavily: 14, wikipedia: 2" in md and "| 3 (1 claims) | 2 (1 claims) | 1 |" in md

    plain = [r.model_copy(update=dict.fromkeys(DATASET_FIELDS)) for r in recs]
    m = score.score_system(plain, gold)
    assert "media" not in m and "search" not in m
    assert "Media and live search" not in score.to_markdown({"full": m})
