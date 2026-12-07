"""Offline tests for the eval runner (fake LLM client, fake search backend, a tiny fake gold
set: no real data and no real model)."""

import json
import os
import re
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from src import llm
from src.baselines import majority_vote
from src.baselines.single_agent import PlanOutput, ReadOutput, SingleAgentResult, VerdictOutput
from src.eval import runner
from src.eval.averitec import AveritecGold, EvalItem
from src.eval.records import ResultRecord, load_records
from src.eval.runner import RunConfig, run_system
from src.schemas import (
    DebaterTurn,
    EvidenceQuote,
    EvidenceReview,
    LabelWeights,
    MainClaimDecision,
    MainJudgeOutput,
    Post,
    ReaderOutput,
    ReaderQuote,
    SearchQuery,
    SearchResult,
    SubJudgeOutput,
)
from src.tools import evidence_store, guard

GOLD_TEXT = "ZZGOLD-JUSTIFICATION-ZZ"
GOLD_MARKERS = [GOLD_TEXT, "ZZGOLD-QUESTION-ZZ", "ZZGOLD-SPEAKER-ZZ", "zzgold-article.example"]
LABELS = ["Supported", "Refuted", "Not Enough Evidence", "Conflicting Evidence/Cherrypicking"]


def make_items(n=12, ids=None):
    ids = ids or [100 - 7 * i for i in range(n)]  # deliberately not in order
    items = []
    for k, idx in enumerate(ids):
        post = Post(post_id=f"averitec-dev-{idx}", text=f"Claim number {idx} is true.",
                    source="averitec", ks_claim_id=idx)
        gold = AveritecGold(
            label=LABELS[k % 4], justification=GOLD_TEXT,
            questions=[{"question": "ZZGOLD-QUESTION-ZZ"}], speaker="ZZGOLD-SPEAKER-ZZ",
            fact_checking_article="https://zzgold-article.example/x")
        items.append(EvalItem(ks_claim_id=idx, post=post, gold=gold))
    return items


def Q(query, tool="web_search"):
    return SearchQuery(tool=tool, query=query, purpose="p")


@pytest.fixture
def world(monkeypatch, tmp_path):
    """A fake model for all four systems and a fake knowledge-store search. `w.calls` lists
    every model call; `w.backend_ks` the claim index each search was made for."""
    w = SimpleNamespace(calls=[], backend_ks=[], tool="web_search", fail=set(), tokens=(100, 20))

    def parse(**kw):
        fmt, text = kw["text_format"], kw["input"]
        w.calls.append(kw)
        if fmt.__name__ in w.fail:
            raise RuntimeError("model down")
        if fmt is PlanOutput:
            parsed = PlanOutput(queries=[Q("q1", w.tool), Q("q2")])
        elif fmt is ReadOutput:
            m = re.search(r'<source id="1"[^>]*>\n(.*?)\n</source>', text, re.S)
            parsed = ReadOutput(
                quotes=[ReaderQuote(source_id=1, quote=m.group(1).split("\n")[0],
                                    stance="refutes", note="n")] if m else [],
                enough=True, next_queries=[])
        elif fmt is VerdictOutput:
            ids = re.findall(r'<evidence id="(ev_[0-9a-f]+)"', text)
            parsed = VerdictOutput(reasoning="r", label="Refuted", confidence=80,
                                   key_evidence_ids=ids[:1])
        elif fmt is DebaterTurn:
            side = "sup" if "You are the Supporter" in kw["instructions"] else "skp"
            opening = "round 1 of" in text
            parsed = DebaterTurn(argument="arg", targets=[], concede=False,
                                 queries=[Q(f"{side}-q1", w.tool)] if opening else [])
        elif fmt is ReaderOutput:
            m = re.search(r'<source id="1"[^>]*>\n(.*?)\n</source>', text, re.S)
            parsed = ReaderOutput(quotes=[ReaderQuote(
                source_id=1, quote=m.group(1).split("\n")[0], stance="refutes", note="n")])
        elif fmt is SubJudgeOutput:
            ids = re.findall(r'<evidence id="(ev_[0-9a-f]+)"', text)
            parsed = SubJudgeOutput(
                evidence_review=[EvidenceReview(evidence_id=i, relevance="direct",
                                                stance="refutes", reliability="reliable",
                                                note="n") for i in ids],
                stronger_side="skeptic", reasoning=f"[{ids[0]}]",
                label_weights=LabelWeights(supported=5, refuted=85, not_enough_evidence=5,
                                           conflicting_evidence_cherrypicking=5),
                key_evidence_ids=ids[:1])
        else:  # MainJudgeOutput; anything else (a Claim Finder call) is a bug: KeyError
            parsed = {MainJudgeOutput: MainJudgeOutput(
                cross_claim_findings=[], decisions=[MainClaimDecision(
                    claim_number=1, stronger_side="skeptic", reasoning="See [E1].",
                    label="Refuted", confidence=90, key_evidence_refs=["E1"])])}[fmt]
        return SimpleNamespace(id="r", status="completed", output_parsed=parsed,
                               usage=SimpleNamespace(input_tokens=w.tokens[0],
                                                     output_tokens=w.tokens[1]))

    def backend(query, c, n):
        w.backend_ks.append(c.ks_claim_id)
        return [SearchResult(url=f"https://{query}.example.com/a",
                             content=f"Page about {query}. Second sentence.",
                             source_tool="web_search", backend="fake", query=query)]

    monkeypatch.setattr(llm, "get_client",
                        lambda: SimpleNamespace(responses=SimpleNamespace(parse=parse)))
    monkeypatch.setitem(guard.BACKENDS, "web_search", backend)
    monkeypatch.delenv("LOCAL_SEARCH", raising=False)
    w.cfg = RunConfig(run_name="t", out_dir=tmp_path / "runs" / "t")
    return w


def trace_events(cfg, record, name=None):
    path = cfg.out_dir / record.trace_path
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    return [e for e in rows if name is None or e["event"] == name]


# ------------------------------------------------------------------ the four systems


@pytest.mark.parametrize("system", ["full", "single", "majority", "no_skeptic"])
def test_each_system_returns_one_complete_record(world, system):
    (item,) = make_items(1, [7])
    rec = runner.SYSTEMS[system](item, world.cfg)
    assert isinstance(rec, ResultRecord) and rec.error is None
    assert (rec.system, rec.ks_claim_id, rec.repeat, rec.post_id) == (
        system, 7, 0, "averitec-dev-7")
    assert rec.label == "Refuted" and rec.evidence and rec.stop_reason
    assert rec.evidence_ids and set(rec.evidence_ids) <= {e.id for e in rec.evidence}
    # every LLM call is in the claim's token count (judges included)
    assert rec.llm_calls == len(world.calls) > 0
    assert rec.total_tokens == rec.input_tokens + rec.output_tokens == len(world.calls) * 120
    assert rec.searches <= 8 and not rec.over_budget
    assert rec.model and rec.trace_path == f"traces/{system}_7_r0.jsonl"
    assert (world.cfg.out_dir / rec.trace_path).exists()
    assert (len(rec.votes) == 3) == (system == "majority")


def test_full_system_runs_both_judges_and_skips_the_claim_finder(world):
    (item,) = make_items(1, [7])
    runner.run_full(item, world.cfg)
    names = [c["text_format"].__name__ for c in world.calls]
    assert names.count("SubJudgeOutput") == 1 and names.count("MainJudgeOutput") == 1
    assert "ClaimFinderOutput" not in names
    assert "DebaterTurn" in names and names.count("ReaderOutput") == 2  # 2 sides, round 1


def test_single_and_majority_use_no_reader_or_judges(world):
    (item,) = make_items(1, [7])
    runner.run_single(item, world.cfg)
    runner.run_majority(item, world.cfg)
    names = {c["text_format"].__name__ for c in world.calls}
    assert names == {"PlanOutput", "ReadOutput", "VerdictOutput"}


def test_the_claim_is_used_exactly_as_given(world):
    (item,) = make_items(1, [7])
    for system in runner.SYSTEMS:
        world.calls.clear()
        runner.SYSTEMS[system](item, world.cfg)
        assert any("<claim>Claim number 7 is true.</claim>" in c["input"] for c in world.calls)


def test_every_search_goes_to_the_claims_own_knowledge_store(world):
    items = make_items(2, [7, 9])
    for it in items:
        runner.run_single(it, world.cfg)
    assert set(world.backend_ks) == {7, 9} and world.backend_ks[0] == 7
    assert os.environ["LOCAL_SEARCH"] == "true"


# ------------------------------------------------------------------ no gold, no store, web only


def test_no_gold_text_in_any_prompt_or_record(world):
    items = make_items(2, [7, 9])
    recs = [runner.SYSTEMS[s](it, world.cfg) for s in runner.SYSTEMS for it in items]
    assert world.calls
    for c in world.calls:
        text = c["instructions"] + c["input"]
        assert not any(m in text for m in GOLD_MARKERS)
    for rec in recs:
        dumped = rec.model_dump_json()
        assert not any(m in dumped for m in GOLD_MARKERS)
    # the record has no gold field at all
    gold_fields = set(AveritecGold.model_fields) - {"label"}
    assert not gold_fields & set(ResultRecord.model_fields)
    assert "gold" not in " ".join(ResultRecord.model_fields)


def test_no_system_writes_to_a_shared_evidence_store(world, monkeypatch):
    def boom(*a, **kw):
        raise AssertionError("the shared evidence store was used")
    monkeypatch.setattr(evidence_store.EvidenceStore, "__init__", boom)
    monkeypatch.setattr(evidence_store.EvidenceStore, "add", boom)
    (item,) = make_items(1, [7])
    for system in runner.SYSTEMS:
        assert runner.SYSTEMS[system](item, world.cfg).error is None


def test_scored_budgets_allow_only_web_search_and_leave_the_team_config_alone():
    from src.config import load_budgets
    assert runner.scored_budgets().tools.allowed_search_tools == ["web_search"]
    assert load_budgets().tools.allowed_search_tools == [
        "web_search", "wikipedia_search", "scholar_search"]
    assert RunConfig("x", None).budgets.tools.allowed_search_tools == ["web_search"]


@pytest.mark.parametrize("system", ["full", "single", "majority", "no_skeptic"])
def test_other_search_tools_are_rerouted_to_web_search(world, system):
    world.tool = "wikipedia_search"  # the model asks for Wikipedia; scored runs are web only
    (item,) = make_items(1, [7])
    rec = runner.SYSTEMS[system](item, world.cfg)
    assert rec.error is None and rec.evidence
    assert trace_events(world.cfg, rec, "rerouted")
    assert not [e for e in trace_events(world.cfg, rec, "tool_call")
                if e["data"]["tool"] == "wikipedia_search"]
    for c in world.calls:  # the prompts do not offer the other tools either
        if c["text_format"] in (PlanOutput, ReadOutput):
            assert "wikipedia_search" not in c["instructions"]


# ------------------------------------------------------------------ failures and budgets


@pytest.mark.parametrize("system", ["full", "single", "majority", "no_skeptic"])
def test_a_model_that_is_down_gives_a_record_not_an_exception(world, system):
    world.fail = {"PlanOutput", "DebaterTurn", "ReaderOutput", "SubJudgeOutput",
                  "MainJudgeOutput", "ReadOutput", "VerdictOutput"}
    (item,) = make_items(1, [7])
    rec = runner.SYSTEMS[system](item, world.cfg)
    assert rec.label == "Not Enough Evidence" and rec.evidence == [] and rec.evidence_ids == []
    assert rec.stop_reason in {"error", "no_evidence"}


def test_a_crashing_system_becomes_an_error_record(world, monkeypatch):
    def crash(frame):
        raise ValueError("kaboom")
    monkeypatch.setattr(runner, "_work_single", crash)
    (item,) = make_items(1, [7])
    rec = runner.run_single(item, world.cfg)
    assert (rec.label, rec.decided_by, rec.stop_reason) == ("Not Enough Evidence", "rule", "error")
    assert "kaboom" in rec.error and rec.confidence == 0


def test_a_failed_claim_graph_is_handled_like_check_claim(world, monkeypatch):
    class Broken:
        def invoke(self, *a, **kw):
            raise RuntimeError("graph down")
    monkeypatch.setattr(runner, "_claim_graph", lambda: Broken())
    (item,) = make_items(1, [7])
    rec = runner.run_full(item, world.cfg)
    assert rec.stop_reason == "error" and "graph down" in rec.error
    assert (rec.label, rec.decided_by) == ("Not Enough Evidence", "rule")
    assert trace_events(world.cfg, rec, "claim_failed")


def test_over_budget_flags(world, monkeypatch):
    def fat(frame):
        time.sleep(0.15)
        return dict(label="Refuted", confidence=50, decided_by="llm", evidence_ids=[],
                    evidence=[], stop_reason="max_rounds", searches=9, error=None)
    monkeypatch.setattr(runner, "_work_single", fat)
    budgets = runner.scored_budgets()
    budgets = budgets.model_copy(update={"debate": budgets.debate.model_copy(
        update={"max_seconds_per_claim": 0.05})})
    (item,) = make_items(1, [7])
    rec = runner.run_single(item, RunConfig("t", world.cfg.out_dir, budgets=budgets))
    assert (rec.over_budget_searches, rec.over_budget_seconds, rec.over_budget_tokens) == \
        (True, True, False)
    assert rec.over_budget


def test_over_budget_tokens_uses_the_actual_count(world):
    world.tokens = (40000, 25000)  # one call is already over 60K
    (item,) = make_items(1, [7])
    rec = runner.run_single(item, world.cfg)
    assert rec.total_tokens > 60000 and rec.over_budget_tokens and not rec.over_budget_searches


# ------------------------------------------------------------------ many claims


def test_claims_run_in_batches_of_5_sorted_by_knowledge_store_index(world, monkeypatch):
    log = []
    monkeypatch.setattr(runner.search, "_load_ks",
                        SimpleNamespace(cache_clear=lambda: log.append("clear")))

    def fake_system(item, cfg):
        log.append(item.ks_claim_id)
        return _record(item, cfg)
    monkeypatch.setitem(runner.SYSTEMS, "single", fake_system)
    items = make_items(12)
    run_system("single", items, world.cfg)
    ids = sorted(it.ks_claim_id for it in items)
    assert log == ["clear", *ids[:5], "clear", *ids[5:10], "clear", *ids[10:]]


def _record(item, cfg, system="single", error=None):
    return ResultRecord(
        run_name=cfg.run_name, system=system, repeat=cfg.repeat, ks_claim_id=item.ks_claim_id,
        post_id=item.post.post_id, claim_id="c", label="Refuted", confidence=1, decided_by="llm",
        evidence_ids=[], evidence=[], stop_reason="max_rounds", error=error)


def test_resume_skips_finished_claims_and_retry_errors_reruns_failed_ones(world, monkeypatch):
    ran = []

    def flaky(item, cfg):
        ran.append(item.ks_claim_id)
        return _record(item, cfg, error="boom" if item.ks_claim_id == 93 and len(ran) < 4
                       else None)
    monkeypatch.setitem(runner.SYSTEMS, "single", flaky)
    items = make_items(3, [86, 93, 100])
    made = run_system("single", items, world.cfg)
    assert [r.ks_claim_id for r in made] == [86, 93, 100]

    assert run_system("single", items, world.cfg) == []  # everything has a record
    assert ran == [86, 93, 100]

    again = run_system("single", items, world.cfg, retry_errors=True)
    assert [r.ks_claim_id for r in again] == [93]  # only the failed one
    recs = load_records(world.cfg.out_dir / "single.jsonl")
    assert recs[("single", 93, 0)].error is None  # the newer line wins
    assert len((world.cfg.out_dir / "single.jsonl").read_text().splitlines()) == 4


def test_retry_errors_keeps_the_failed_runs_trace_as_err_n(world, monkeypatch):
    attempts = []

    def failing(item, cfg):
        trace = cfg.trace_file("single", item.ks_claim_id)
        trace.parent.mkdir(parents=True, exist_ok=True)
        trace.write_text(f"attempt {len(attempts) + 1}\n")
        attempts.append(item.ks_claim_id)
        return _record(item, cfg, error="boom" if len(attempts) < 3 else None)
    monkeypatch.setitem(runner.SYSTEMS, "single", failing)
    items = make_items(1, [93])
    traces = world.cfg.out_dir / "traces"

    run_system("single", items, world.cfg)  # attempt 1 fails
    run_system("single", items, world.cfg, retry_errors=True)  # attempt 2 fails again
    run_system("single", items, world.cfg, retry_errors=True)  # attempt 3 works
    assert run_system("single", items, world.cfg, retry_errors=True) == []  # nothing to retry

    assert (traces / "single_93_r0.jsonl").read_text() == "attempt 3\n"
    assert (traces / "single_93_r0.err1.jsonl").read_text() == "attempt 1\n"
    assert (traces / "single_93_r0.err2.jsonl").read_text() == "attempt 2\n"
    assert len(list(traces.iterdir())) == 3  # no trace was deleted, no extra one made


def _trace_system(skipped_ids):
    """A fake system: each claim writes a trace; the claims in `skipped_ids` have a
    search_skipped event in it."""
    ran = []

    def system(item, cfg):
        trace = cfg.trace_file("single", item.ks_claim_id)
        trace.parent.mkdir(parents=True, exist_ok=True)
        lines = [{"event": "llm_call", "run_id": "r"}]
        if item.ks_claim_id in skipped_ids:
            lines.append({"event": "search_skipped", "run_id": "r", "status": "error"})
        trace.write_text("".join(json.dumps(x) + "\n" for x in lines))
        ran.append(item.ks_claim_id)
        return _record(item, cfg)
    return system, ran


def test_retry_tool_failures_reruns_a_claim_with_skipped_searches_and_skips_a_clean_one(
        world, monkeypatch):
    system, ran = _trace_system({93})
    monkeypatch.setitem(runner.SYSTEMS, "single", system)
    items = make_items(2, [86, 93])
    run_system("single", items, world.cfg)
    assert ran == [86, 93]

    assert run_system("single", items, world.cfg) == []  # off by default: nothing reruns
    system2, ran2 = _trace_system(set())  # the rerun of 93 has no tool failure this time
    monkeypatch.setitem(runner.SYSTEMS, "single", system2)
    again = run_system("single", items, world.cfg, retry_tool_failures=True)
    assert [r.ks_claim_id for r in again] == [93] and ran2 == [93]  # 86 was clean
    traces = world.cfg.out_dir / "traces"
    assert sorted(p.name for p in traces.iterdir()) == [
        "single_86_r0.jsonl", "single_93_r0.err1.jsonl", "single_93_r0.jsonl"]
    assert "search_skipped" in (traces / "single_93_r0.err1.jsonl").read_text()  # old trace kept
    assert run_system("single", items, world.cfg, retry_tool_failures=True) == []  # now clean


def test_the_claim_line_counts_skipped_searches_only_when_there_are_some(
        world, monkeypatch, capsys):
    system, _ = _trace_system({93})
    monkeypatch.setitem(runner.SYSTEMS, "single", system)
    run_system("single", make_items(2, [86, 93]), world.cfg)
    lines = capsys.readouterr().out.splitlines()
    assert "skipped searches" not in next(x for x in lines if "claim 86" in x)
    assert "1 skipped searches" in next(x for x in lines if "claim 93" in x)


def test_a_first_run_or_a_resume_renames_nothing(world, monkeypatch):
    def system(item, cfg):
        trace = cfg.trace_file("single", item.ks_claim_id)
        trace.parent.mkdir(parents=True, exist_ok=True)
        trace.write_text("t\n")
        return _record(item, cfg)
    monkeypatch.setitem(runner.SYSTEMS, "single", system)
    items = make_items(2, [86, 93])
    run_system("single", items, world.cfg)
    run_system("single", items, world.cfg, retry_errors=True)
    assert sorted(p.name for p in (world.cfg.out_dir / "traces").iterdir()) == [
        "single_86_r0.jsonl", "single_93_r0.jsonl"]


def test_majority_record_evidence_ids_are_the_winning_voters_only(world, monkeypatch):
    def voted(labels):
        def fake_single(claim, ctx, **kw):
            k = int(ctx.run_id.rsplit("-v", 1)[1])  # voter number, 1-based
            ev = EvidenceQuote(
                evidence_id=f"ev_{k}", claim_id=claim.claim_id, claim_text=claim.text,
                quote="q", url=f"https://v{k}.example.com", stance="refutes",
                found_by="single_agent", round=1, source_tool="web_search", backend="fake",
                query="q")
            return SingleAgentResult(
                claim_id=claim.claim_id, claim_text=claim.text, label=labels[k - 1],
                confidence=60, reasoning="r", key_evidence_ids=[f"ev_{k}"], evidence=[ev],
                stop_reason="max_rounds", rounds_completed=1, searches=1, decided_by="llm")
        return fake_single

    item = make_items(1, [93])[0]
    monkeypatch.setattr(majority_vote, "run_single_agent",
                        voted(["Refuted", "Supported", "Refuted"]))
    won = runner.run_majority(item, world.cfg)
    assert won.label == "Refuted" and won.evidence_ids == ["ev_1", "ev_3"]
    assert sorted(e.id for e in won.evidence) == ["ev_1", "ev_2", "ev_3"]

    monkeypatch.setattr(majority_vote, "run_single_agent",
                        voted(["Refuted", "Supported", "Conflicting Evidence/Cherrypicking"]))
    split = runner.run_majority(item, world.cfg)
    assert split.label == "Not Enough Evidence" and split.evidence_ids == []
    assert len(split.evidence) == 3  # the evidence list still holds every voter's

    def crash(claim, ctx, **kw):
        raise RuntimeError("down")
    monkeypatch.setattr(majority_vote, "run_single_agent", crash)
    failed = runner.run_majority(item, world.cfg)
    assert failed.evidence_ids == [] and failed.evidence == []
    assert failed.label == "Not Enough Evidence"


def test_each_record_is_written_as_soon_as_it_finishes(world, monkeypatch):
    path = world.cfg.out_dir / "single.jsonl"
    sizes = []

    def spy(item, cfg):
        sizes.append(len(path.read_text().splitlines()) if path.exists() else 0)
        return _record(item, cfg)
    monkeypatch.setitem(runner.SYSTEMS, "single", spy)
    run_system("single", make_items(3), world.cfg)
    assert sizes == [0, 1, 2]


def test_repeats_are_separate_keys_with_their_own_traces(world):
    (item,) = make_items(1, [7])
    run_system("single", [item], world.cfg)
    run_system("single", [item], replace(world.cfg, repeat=1))
    recs = load_records(world.cfg.out_dir / "single.jsonl")
    assert set(recs) == {("single", 7, 0), ("single", 7, 1)}
    assert recs[("single", 7, 1)].trace_path == "traces/single_7_r1.jsonl"


def test_workers_run_claims_in_parallel_and_still_write_every_record(world):
    items = make_items(7)
    made = run_system("single", items, world.cfg, workers=3)
    assert len(made) == 7
    assert len(load_records(world.cfg.out_dir / "single.jsonl")) == 7


# ------------------------------------------------------------------ slice, manifest, CLI


def test_repeat_slice_is_stratified_deterministic_and_uses_claim_indices():
    items = make_items(40, [3 * i + 1 for i in range(40)])
    ids = runner.repeat_slice(items, 20)
    assert ids == runner.repeat_slice(items, 20) and len(ids) == 20
    assert ids == sorted(ids) and set(ids) <= {it.ks_claim_id for it in items}
    by_id = {it.ks_claim_id: it.gold.label for it in items}
    assert {lab: sum(by_id[i] == lab for i in ids) for lab in LABELS} == dict.fromkeys(LABELS, 5)


def test_manifest_has_the_run_setup_and_keeps_the_first_repeat_slice(world):
    items = make_items(12)
    m1 = runner.write_manifest(world.cfg, items, [1, 2], {"system": "single"})
    m2 = runner.write_manifest(world.cfg, items, [8, 9], {"system": "full"})
    assert m1["repeat_slice"] == m2["repeat_slice"] == [1, 2]
    assert m2["claim_indices"] == sorted(it.ks_claim_id for it in items)
    assert m2["budgets"]["tools"]["allowed_search_tools"] == ["web_search"]
    assert m2["claim_budget"] == {"searches": 8, "tokens": 60000, "seconds": 300}
    assert m2["model"] and "git_commit" in m2 and m2["created_at"] == m1["created_at"]
    assert [i["system"] for i in m2["invocations"]] == ["single", "full"]
    assert json.loads((world.cfg.out_dir / "manifest.json").read_text()) == m2


def test_cli_runs_the_slice_and_the_repeat_passes(world, monkeypatch, tmp_path):
    items = make_items(12)
    monkeypatch.setattr(runner, "load_averitec", lambda: items)
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(runner, "REPEAT_SLICE", 4)
    monkeypatch.setitem(runner.SYSTEMS, "single", lambda item, cfg: _record(item, cfg))

    runner.main(["--system", "single", "--run-name", "r1", "--limit", "5"])
    out = tmp_path / "runs" / "r1"
    recs = load_records(out / "single.jsonl")
    assert sorted(k[1] for k in recs) == sorted(it.ks_claim_id for it in items)[:5]

    runner.main(["--system", "single", "--slice", "repeat50", "--repeat", "2",
                 "--run-name", "r1"])
    manifest = json.loads((out / "manifest.json").read_text())
    assert len(manifest["repeat_slice"]) == 4
    recs = load_records(out / "single.jsonl")
    for k in manifest["repeat_slice"]:
        assert {("single", k, 1), ("single", k, 2)} <= set(recs)
    assert not [k for k in recs if k[2] > 0 and k[1] not in manifest["repeat_slice"]]


# ------------------------------------------------------------------ single_forced


def test_single_forced_writes_its_own_records_with_the_forced_agent(world):
    items = make_items(3)
    made = run_system("single_forced", items, world.cfg)
    recs = load_records(world.cfg.out_dir / "single_forced.jsonl")
    assert len(made) == len(recs) == 3 and {k[0] for k in recs} == {"single_forced"}
    rec = made[0]
    assert rec.error is None and rec.label == "Refuted" and rec.evidence
    assert rec.trace_path.startswith("traces/single_forced_")
    (stop,) = trace_events(world.cfg, rec, "stop")
    assert stop["data"]["force_budget"] is True
    assert trace_events(world.cfg, rec, "replan")  # the fake reader never asks for more
    formats = {c["text_format"] for c in world.calls}
    assert formats == {PlanOutput, ReadOutput, VerdictOutput}  # no Reader, no judges
    assert not (world.cfg.out_dir / "single.jsonl").exists()


def test_single_forced_joins_a_finished_run_without_changing_its_manifest(
        world, monkeypatch, tmp_path):
    items = make_items(12)
    monkeypatch.setattr(runner, "load_averitec", lambda: items)
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(runner, "REPEAT_SLICE", 4)
    monkeypatch.setitem(runner.SYSTEMS, "single", lambda item, cfg: _record(item, cfg))
    monkeypatch.setitem(runner.SYSTEMS, "single_forced",
                        lambda item, cfg: _record(item, cfg, system="single_forced"))
    runner.main(["--system", "single", "--run-name", "r1"])
    out = tmp_path / "runs" / "r1"
    before = json.loads((out / "manifest.json").read_text())
    before["git_commit"] = "the-original-commit"
    (out / "manifest.json").write_text(json.dumps(before))

    monkeypatch.setenv("OPENAI_BASE_URL", "https://user:s3cret@proxy.example.com/v1")
    runner.main(["--system", "single_forced", "--run-name", "r1", "--limit", "2"])
    runner.main(["--system", "single_forced", "--slice", "repeat50", "--repeat", "2",
                 "--run-name", "r1"])
    after = json.loads((out / "manifest.json").read_text())
    assert {k: v for k, v in after.items() if k != "invocations"} == \
        {k: v for k, v in before.items() if k != "invocations"}
    assert [i["system"] for i in after["invocations"]] == ["single"] + ["single_forced"] * 2
    own_text = (out / "manifest_single_forced.json").read_text()
    own = json.loads(own_text)
    assert own["api_host"] == "proxy.example.com" and "s3cret" not in own_text
    assert own["model"] and "git_commit" in own and len(own["invocations"]) == 2
    recs = load_records(out / "single_forced.jsonl")
    assert {k[1] for k in recs if k[2] > 0} == set(before["repeat_slice"])  # the run's slice
    assert len([k for k in recs if k[2] == 0]) == 2


def test_api_host_without_a_base_url(monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    assert runner.api_host() == "api.openai.com (default)"
