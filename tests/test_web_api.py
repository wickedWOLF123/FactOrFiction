"""Offline tests for the web API (fake LLM + fake search, real graph and threads)."""

import json
import os
import time

import pytest
from fastapi.testclient import TestClient
from test_graph import decision, world  # noqa: F401  (world is a fixture)

from src import llm
from src.app import runs as runs_module
from src.app.api import create_app
from src.app.runs import RESTARTED, RunManager, public_event
from src.schemas import MainJudgeOutput, TraceEvent
from src.tools import guard

TEXT = "Cats are fish. Dogs are mammals."


@pytest.fixture
def web(world, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("OPENAI_BASE_URL", "")
    monkeypatch.setenv("LOCAL_SEARCH", "true")  # the app sets it to false; restored after
    monkeypatch.setenv("EVIDENCE_DB", str(tmp_path / "evidence.db"))
    monkeypatch.setattr(runs_module, "TRACES_DIR", tmp_path / "traces")
    world.folder = tmp_path / "web_runs"
    world.manager = RunManager(world.folder)
    with TestClient(create_app(world.manager)) as client:
        world.http = client

        def wait(run_id, *statuses):
            deadline = time.time() + 20
            while time.time() < deadline:
                check = client.get(f"/api/checks/{run_id}").json()
                if check["status"] in statuses:
                    return check
                time.sleep(0.02)
            raise AssertionError(f"still {check['status']}, wanted {statuses}")

        def start(text=TEXT, **extra):
            res = client.post("/api/checks", json={"text": text, **extra})
            assert res.status_code == 201, res.text
            return res.json()["id"]

        world.wait, world.start = wait, start
        yield world


def needs_review(web):
    web.judge = lambda n: MainJudgeOutput(
        cross_claim_findings=[], decisions=[decision(1, confidence=30), decision(2)])
    run_id = web.start()
    return run_id, web.wait(run_id, "needs_review")


def sse(web, run_id, **headers):
    text = web.http.get(f"/api/checks/{run_id}/events", headers=headers).text
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


def test_check_runs_to_a_delivered_result(web):
    run_id = web.start(claim_date="2024-01-01")
    check = web.wait(run_id, "delivered")
    assert check["post"]["claim_date"] == "2024-01-01" and check["finished_at"]
    result = check["result"]
    assert [c["text"] for c in check["claims"]] == web.claims
    assert result["report"]["overall_label"] == "Refuted"
    assert [r["claim"]["rank"] for r in result["claim_results"]] == [0, 1]
    assert result["gate"] == {"deliver": True, "reasons": []} and result["review"] is None
    stats = check["stats"]
    assert stats["llm_calls"] == len(web.calls) and stats["tokens"] == 120 * len(web.calls)
    assert stats["searches"] == 4 and stats["search_backends"] == ["fake"]
    assert check["problems"] == [] and check["error"] is None


def test_events_hold_the_claims_and_end_with_the_status(web):
    run_id = web.start()
    web.wait(run_id, "delivered")
    events = sse(web, run_id)
    assert events == web.http.get(f"/api/checks/{run_id}/trace").json()
    names = [e["event"] for e in events]
    assert names[-1] == "run_status" and events[-1]["data"]["status"] == "delivered"
    assert names.count("claims") == 1
    claims = next(e for e in events if e["event"] == "claims")["data"]["claims"]
    assert [c["text"] for c in claims] == web.claims
    # a browser that reconnects gets only what it missed
    assert len(sse(web, run_id, **{"last-event-id": str(len(events) - 3)})) == 2


def test_live_stream_follows_a_run_to_its_end(web):
    run_id = web.start()
    events = sse(web, run_id)  # opened while it runs (or just after): returns at the end
    assert events[-1]["data"] == {"status": "delivered"}


def test_paused_run_shows_its_draft_and_approve_delivers_it(web):
    run_id, check = needs_review(web)
    assert check["review_request"]["reasons"] == ["claim 1: low confidence (30)"]
    assert check["result"]["report"]["headline"] and check["finished_at"] is None
    assert "how_to_resume" not in check["review_request"]
    summary = web.http.get("/api/checks").json()[0]
    assert summary["reasons"] == ["claim 1: low confidence (30)"] and summary["n_claims"] == 2
    res = web.http.post(f"/api/checks/{run_id}/review",
                        json={"action": "approve", "reviewer": "Ana", "note": "ok"})
    assert res.status_code == 200 and res.json()["status"] == "running"
    done = web.wait(run_id, "delivered_after_review")
    assert done["result"]["review"]["reviewer"] == "Ana"
    assert done["result"]["gate"]["deliver"] is False  # the decision before the review
    # the old "needs_review" status is not replayed, or the browser would stop too early
    statuses = [e["data"]["status"] for e in sse(web, run_id) if e["event"] == "run_status"]
    assert statuses == ["delivered_after_review"]


def test_edit_rewrites_the_report_with_the_new_label(web):
    run_id, check = needs_review(web)
    claim = check["review_request"]["claims"][1]["claim_id"]
    web.http.post(f"/api/checks/{run_id}/review",
                  json={"action": "edit", "labels": {claim: "Supported"}, "note": "n"})
    done = web.wait(run_id, "delivered_after_review")
    assert done["result"]["report"]["claim_rows"][1]["label"] == "Supported"
    assert done["result"]["verdict"]["claims"][1]["decided_by"] == "human"
    assert done["result"]["gate"]["reasons"] == ["claim 1: low confidence (30)"]


def test_reject_ends_the_run_and_a_second_review_is_refused(web):
    run_id, _ = needs_review(web)
    web.http.post(f"/api/checks/{run_id}/review", json={"action": "reject"})
    assert web.wait(run_id, "rejected")["result"]["review"]["action"] == "reject"
    again = web.http.post(f"/api/checks/{run_id}/review", json={"action": "approve"})
    assert again.status_code == 409


def test_waiting_for_review_does_not_block_other_checks(web):
    for _ in range(runs_module.MAX_ACTIVE + 1):
        needs_review(web)
    web.judge = lambda n: MainJudgeOutput(
        cross_claim_findings=[], decisions=[decision(i) for i in range(1, n + 1)])
    web.wait(web.start(), "delivered")


def test_no_ai_at_all_is_a_failed_check_not_an_answer(web):
    web.fail_agents = {"ClaimFinderOutput", "DebaterTurn"}
    check = web.wait(web.start(), "failed")
    assert check["error"] == runs_module.NO_LLM and check["result"] is None


def test_no_search_at_all_is_a_failed_check_not_an_answer(web, monkeypatch):
    def down(query, ctx, n):
        raise RuntimeError("search down")

    monkeypatch.setitem(guard.BACKENDS, "web_search", down)
    check = web.wait(web.start(), "failed")
    assert check["error"] == runs_module.NO_SEARCH


def test_partial_failures_are_reported_with_the_answer(web):
    web.fail_agents = {"MainJudgeOutput", "WriterOutput"}
    web.fail_claim = "Cats are fish."
    check = web.wait(web.start(), "delivered")
    assert "2 debate turn(s) failed." in check["problems"]
    assert len(check["problems"]) == 3  # + main judge + writer


def test_unexpected_crash_fails_the_run_without_leaking_details(web):
    def broken():
        raise RuntimeError("secret sk-123")

    web.manager._graph_factory = broken
    check = web.wait(web.start(), "failed")
    assert "RuntimeError" in check["error"] and "sk-123" not in json.dumps(check)


def test_error_details_stay_out_of_the_browser():
    event = public_event(TraceEvent(run_id="r", event="llm_call", status="error", data={
        "error": "AuthenticationError('bad key sk-123')", "note": "llm_failed: sk-123"}))
    assert event["data"] == {"error": "AuthenticationError", "note": "llm_failed"}


@pytest.mark.parametrize("body", [
    {"text": ""}, {"text": "   "}, {"text": "x" * 4001}, {"text": "a", "claim_date": "2999-01-01"},
    {"text": "a", "claim_date": "soon"}, {"text": "a", "extra": 1}, {}])
def test_bad_input_is_refused(web, body):
    assert web.http.post("/api/checks", json=body).status_code == 422
    assert web.http.get("/api/checks").json() == []


def test_bad_reviews_are_refused(web):
    run_id, check = needs_review(web)
    claim = check["review_request"]["claims"][0]["claim_id"]
    for body in ({"action": "publish"}, {"action": "edit", "labels": {claim: "Maybe"}}, {}):
        assert web.http.post(f"/api/checks/{run_id}/review", json=body).status_code == 422
    assert web.http.get(f"/api/checks/{run_id}").json()["status"] == "needs_review"


def test_unknown_ids_and_missing_key(web, monkeypatch):
    for path in ("", "/trace", "/events"):
        assert web.http.get(f"/api/checks/run_nope{path}").status_code == 404
    assert web.http.post("/api/checks/run_nope/review",
                         json={"action": "approve"}).status_code == 404
    monkeypatch.delenv("OPENAI_API_KEY")
    assert web.http.post("/api/checks", json={"text": TEXT}).status_code == 503
    assert web.http.get("/api/health").json()["ok"] is False


def test_a_base_url_that_is_not_an_address_is_explained(web, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "None")
    res = web.http.post("/api/checks", json={"text": TEXT})
    assert res.status_code == 503 and "OPENAI_BASE_URL" in res.json()["detail"]
    monkeypatch.setenv("OPENAI_BASE_URL", "")  # empty = api.openai.com
    assert web.http.get("/api/health").json()["ok"] is True


def test_other_sites_cannot_use_the_server(web):
    assert web.http.get("/api/checks", headers={"host": "evil.example"}).status_code == 400
    form = web.http.post("/api/checks", content='{"text": "hi there"}',
                         headers={"content-type": "text/plain"})  # no CORS preflight needed
    assert form.status_code == 422 and web.http.get("/api/checks").json() == []
    assert "access-control-allow-origin" not in web.http.get(
        "/api/checks", headers={"origin": "https://evil.example"}).headers


def test_too_many_checks_are_refused(web, monkeypatch):
    monkeypatch.setattr(runs_module, "MAX_UNFINISHED", 0)
    assert web.http.post("/api/checks", json={"text": TEXT}).status_code == 429


def test_health_shows_the_model_but_never_the_keys(web, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-very-secret")
    monkeypatch.setenv("REAL_MODEL", "some-model")
    res = web.http.get("/api/health")
    assert res.json()["model"] == llm.default_model() == "some-model"
    assert "sk-very-secret" not in res.text


def test_live_posts_search_the_web_not_the_knowledge_store(web):
    assert os.environ["LOCAL_SEARCH"] == "false"


def test_history_survives_a_restart_but_unfinished_runs_fail(web):
    done = web.start()
    web.wait(done, "delivered")
    paused, _ = needs_review(web)
    time.sleep(0.3)  # a status change is saved to disk just after it is visible
    reloaded = RunManager(web.folder)
    assert reloaded.get(done).check() == web.manager.get(done).check()
    after = reloaded.get(paused)
    assert after.check()["status"] == "failed" and after.check()["error"] == RESTARTED
    events, live = after.events_from(9999)  # a browser that knew an older, longer list
    assert not live and events[-1][1]["data"] == {"status": "failed"}
