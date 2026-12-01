"""Offline tests for uploads in the web API (fake LLM, fake transcriber, real graph)."""

from types import SimpleNamespace

import pytest
from test_graph import world  # noqa: F401  (fixture)
from test_media import MP3, PNG
from test_web_api import TEXT, web  # noqa: F401  (fixture)

from src import llm
from src.agents import media
from src.app import api as api_module
from src.app import runs as runs_module
from src.schemas import ImageReading

UPLOAD = {"X-IsThisReal": "1"}


@pytest.fixture
def mweb(web, monkeypatch):  # noqa: F811
    other = llm.get_client()
    web.image_fails = False

    def parse(**kw):
        if kw["text_format"] is ImageReading:
            if web.image_fails:
                raise RuntimeError("model down sk-secret")
            return SimpleNamespace(id="r", status="completed", output_parsed=ImageReading(
                visible_text="Cats are fish", description="A cat."),
                usage=SimpleNamespace(input_tokens=100, output_tokens=20))
        return other.responses.parse(**kw)

    monkeypatch.setattr(llm, "get_client",
                        lambda: SimpleNamespace(responses=SimpleNamespace(parse=parse)))
    monkeypatch.setattr(media, "whisper_transcribe", lambda path, limits: media.Transcript(
        text="Dogs are mammals.", language="en", seconds=12.0, truncated=False))
    monkeypatch.setattr(media, "_transcripts", {})
    monkeypatch.setattr(media, "audio_available", lambda: True)

    def upload(files, text=TEXT, headers=UPLOAD, **data):
        return web.http.post("/api/checks", data={"text": text, **data}, files=[
            ("files", (name, body, "application/octet-stream")) for name, body in files],
            headers=headers)
    web.upload = upload
    return web


def test_upload_is_accepted_and_the_check_shows_what_was_read(mweb):
    res = mweb.upload([("../../etc/passwd.png", PNG), ("clip", MP3)], claim_date="2024-01-01")
    assert res.status_code == 201, res.text
    check = mweb.wait(res.json()["id"], "delivered")
    items = check["post"]["media"]
    assert [(m["kind"], m["mime"]) for m in items] == [("image", "image/png"),
                                                        ("audio", "audio/mpeg")]
    run_id = check["id"]
    for m in items:  # stored under the run's folder with a generated name
        assert f"/{run_id}/" in m["path"] and "passwd" not in m["path"]
    notes = check["result"]["media_notes"]
    assert notes[0]["visible_text"] == "Cats are fish"
    assert notes[1]["transcript"] == "Dogs are mammals."
    got = mweb.http.get(f"/api/checks/{run_id}/media/0")
    assert got.status_code == 200 and got.content == PNG
    assert got.headers["content-type"] == "image/png"
    assert got.headers["x-content-type-options"] == "nosniff"
    assert mweb.http.get(f"/api/checks/{run_id}/media/2").status_code == 404
    assert mweb.http.get("/api/checks/run_nope/media/0").status_code == 404


def test_media_only_check_without_text(mweb):
    res = mweb.upload([("a.png", PNG)], text="")
    assert res.status_code == 201, res.text
    check = mweb.wait(res.json()["id"], "delivered")
    assert check["post"]["text"] == "" and check["result"]["media_notes"][0]["visible_text"]


def test_bad_type_is_rejected_and_nothing_is_kept(mweb):
    res = mweb.upload([("photo.png", b"<html><script>x</script></html>")])
    assert res.status_code == 415
    assert mweb.http.get("/api/checks").json() == []
    assert not list(mweb.manager.uploads.glob("*/*"))


def test_oversized_is_rejected(mweb, monkeypatch):
    limits = api_module.load_budgets().media.model_copy(update={"max_image_mb": 0.00001})
    monkeypatch.setattr(api_module, "load_budgets", lambda: SimpleNamespace(media=limits))
    res = mweb.upload([("a.png", PNG + b"\x00" * 100)])
    assert res.status_code == 413 and "MB" in res.json()["detail"]
    assert not list(mweb.manager.uploads.glob("*/*"))


def test_whole_body_over_the_cap_is_refused_before_parsing(mweb, monkeypatch):
    monkeypatch.setattr(api_module, "upload_cap", lambda limits: 50)
    assert mweb.upload([("a.png", PNG)]).status_code == 413


def test_too_many_files_and_empty_form_are_refused(mweb):
    assert mweb.upload([(f"{i}.png", PNG) for i in range(3)]).status_code == 422
    assert mweb.upload([("a.mp3", MP3), ("b.mp3", MP3)]).status_code == 422
    assert mweb.upload([], text="  ").status_code == 422
    assert mweb.upload([("a.png", PNG)], claim_date="2999-01-01").status_code == 422
    assert mweb.http.get("/api/checks").json() == []


def test_uploads_need_the_page_header(mweb):
    """A cross-site form can post multipart without a preflight, but not a custom header."""
    assert mweb.upload([("a.png", PNG)], headers={}).status_code == 403
    assert mweb.http.get("/api/checks").json() == []


def test_audio_without_faster_whisper_is_refused_clearly(mweb, monkeypatch):
    monkeypatch.setattr(media, "audio_available", lambda: False)
    res = mweb.upload([("a.mp3", MP3)])
    assert res.status_code == 501 and "uv sync --extra audio" in res.json()["detail"]
    assert mweb.http.get("/api/health").json()["audio"] is False


def test_all_media_failed_without_text_is_not_checked(mweb):
    mweb.image_fails = True
    check = mweb.wait(mweb.upload([("a.png", PNG)], text="").json()["id"], "failed")
    assert check["error"] == runs_module.NO_MEDIA and check["result"] is None


def test_one_failed_image_is_a_problem_not_a_failure(mweb):
    mweb.image_fails = True
    check = mweb.wait(mweb.upload([("a.png", PNG)]).json()["id"], "delivered")
    assert "1 image or recording(s) could not be read." in check["problems"]
    assert "sk-secret" not in str(mweb.http.get(f"/api/checks/{check['id']}/trace").json())


def test_health_lists_the_media_limits(mweb):
    health = mweb.http.get("/api/health").json()
    assert health["media_limits"]["max_images"] == 2 and health["audio"] is True
