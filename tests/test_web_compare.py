"""Offline tests for the side-by-side view: the single-agent baseline on a finished web check."""

import json
import time
from types import SimpleNamespace

import pytest
from test_graph import world  # noqa: F401  (fixture)
from test_web_api import web  # noqa: F401  (fixture)

from src import llm
from src.app import runs as runs_module
from src.app.runs import RESTARTED, RunManager
from src.baselines.single_agent import PlanOutput, ReadOutput, VerdictOutput
from src.schemas import ReaderQuote, SearchQuery

JSON = {"content-type": "application/json"}


@pytest.fixture
def both(web, monkeypatch):  # noqa: F811
    """The web world, plus a fake model for the single agent's three calls."""
    ours = llm.get_client().responses.parse
    web.single_label, web.single_down = "Supported", False

    def parse(**kw):
        fmt, text = kw["text_format"], kw["input"]
        if fmt not in (PlanOutput, ReadOutput, VerdictOutput):
            return ours(**kw)
        if web.single_down:
            raise RuntimeError("model down at https://gateway.example/v1?key=sk-secret")
        if fmt is PlanOutput:
            claim = text.split("<claim>")[1].split("</claim>")[0]
            parsed = PlanOutput(queries=[
                SearchQuery(tool="web_search", query=f"solo {claim}", purpose="p")])
        elif fmt is ReadOutput:
            parsed = ReadOutput(quotes=[ReaderQuote(source_id=1, quote="Page about solo",
                                                    stance="supports", note="n")],
                                enough=True, next_queries=[])
        else:
            ids = [x.split('"')[0] for x in text.split('<evidence id="')[1:]]
            parsed = VerdictOutput(reasoning=f"[{ids[0]}]", label=web.single_label,
                                   confidence=80, key_evidence_ids=ids[:1])
        return SimpleNamespace(id="r", status="completed", output_parsed=parsed,
                               usage=SimpleNamespace(input_tokens=50, output_tokens=10))

    monkeypatch.setattr(llm, "get_client",
                        lambda: SimpleNamespace(responses=SimpleNamespace(parse=parse)))

    def compare(run_id):
        res = web.http.post(f"/api/checks/{run_id}/baseline", headers=JSON)
        assert res.status_code == 202, res.text
        assert res.json()["baseline"]["status"] == "running"
        deadline = time.time() + 20
        while time.time() < deadline:
            baseline = web.http.get(f"/api/checks/{run_id}").json()["baseline"]
            if baseline["status"] != "running":
                return baseline
            time.sleep(0.02)
        raise AssertionError("the baseline is still running")

    web.compare = compare
    return web


def test_baseline_checks_the_same_claims_and_keeps_our_answer(both):
    run_id = both.start()
    ours = both.wait(run_id, "delivered")
    assert ours["baseline"] is None
    baseline = both.compare(run_id)
    assert baseline["status"] == "done" and baseline["error"] is None
    assert baseline["finished_at"] and baseline["overall_label"] == "Supported"
    rows = baseline["claims"]
    assert [r["claim_id"] for r in rows] == [c["claim_id"] for c in ours["claims"]]
    assert all(r["label"] == "Supported" and r["confidence"] == 80 for r in rows)
    assert all(r["evidence"][0]["found_by"] == "single_agent" for r in rows)
    assert all(r["key_evidence_ids"] == [r["evidence"][0]["evidence_id"]] for r in rows)
    stats = baseline["stats"]
    assert stats["llm_calls"] == 6 and stats["tokens"] == 6 * 60 and stats["searches"] == 2
    assert sum(r["tokens"] for r in rows) == stats["tokens"]
    after = both.http.get(f"/api/checks/{run_id}").json()
    assert after["status"] == "delivered" and after["result"] == ours["result"]
    assert after["stats"] == ours["stats"]  # our numbers do not include the baseline's
    traces = list(runs_module.TRACES_DIR.glob(f"*_web_{run_id}_single.jsonl"))
    assert len(traces) == 1 and "single_agent" in traces[0].read_text()


def test_baseline_overall_label_uses_our_rule(both):
    both.single_label = "Refuted"
    run_id = both.start()
    both.wait(run_id, "delivered")
    assert both.compare(run_id)["overall_label"] == "Refuted"


def test_baseline_runs_once_unless_it_failed(both):
    run_id = both.start()
    both.wait(run_id, "delivered")
    both.single_down = True
    failed = both.compare(run_id)
    assert failed["status"] == "failed" and "could not check any claim" in failed["error"]
    assert "sk-secret" not in json.dumps(failed)
    both.single_down = False
    assert both.compare(run_id)["status"] == "done"  # a failed one can be tried again
    again = both.http.post(f"/api/checks/{run_id}/baseline", headers=JSON)
    assert again.status_code == 409


def test_baseline_needs_an_answer_with_claims(both):
    assert both.http.post("/api/checks/run_nope/baseline", headers=JSON).status_code == 404
    both.claims = []  # an opinion post: nothing to compare
    run_id = both.start()
    both.wait(run_id, "delivered")
    assert both.http.post(f"/api/checks/{run_id}/baseline", headers=JSON).status_code == 409
    assert both.http.post(f"/api/checks/{run_id}/baseline").status_code == 415


def test_baseline_survives_a_restart_and_a_running_one_fails(both):
    run_id = both.start()
    both.wait(run_id, "delivered")
    done = both.compare(run_id)
    assert RunManager(both.folder).get(run_id).baseline == done
    path = both.folder / f"{run_id}.json"
    record = json.loads(path.read_text())
    record["baseline"] = {**done, "status": "running"}
    path.write_text(json.dumps(record))
    restarted = RunManager(both.folder).get(run_id)
    assert restarted.baseline["status"] == "failed" and restarted.baseline["error"] == RESTARTED
    assert restarted.status == "delivered"
    del record["baseline"]  # a check saved before the compare view existed
    path.write_text(json.dumps(record))
    assert RunManager(both.folder).get(run_id).baseline is None
