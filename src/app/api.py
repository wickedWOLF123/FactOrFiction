"""Web API for the front end in web/ (contract: web/src/api/types.ts).

    uv run python -m src.app.api                 # http://127.0.0.1:8000
    cd web && VITE_USE_MOCK=false npm run dev    # the UI, talking to it through the Vite proxy

    GET  /api/health                  is it configured? (never any key values)
    GET  /api/checks                  summaries, newest first
    POST /api/checks                  {text, claim_date} -> starts a run in the background
                                      (or multipart: text, claim_date, files; header
                                      X-IsThisReal: 1 required, see `read_upload`)
    GET  /api/checks/{id}             one check, with its result once there is one
    GET  /api/checks/{id}/media/{n}   the n-th file uploaded with that check (check page)
    GET  /api/checks/{id}/trace       all progress events so far
    GET  /api/checks/{id}/events      the same events live (server-sent events)
    POST /api/checks/{id}/review      {action, labels, note, reviewer} -> resumes the run

A prototype for one computer: it listens on localhost only and has NO login, so anyone who
can reach it can use the review form. Add authentication before putting it on a network.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.middleware.trustedhost import TrustedHostMiddleware

from src import llm
from src.agents import media as media_agent
from src.app.runs import (
    BaselineBusy,
    NothingToCompare,
    NotWaitingForReview,
    Run,
    RunManager,
    RunNotFound,
    TooManyRuns,
)
from src.config import REPO_ROOT, MediaLimits, load_budgets
from src.schemas import HumanReview, Label, MediaItem, new_id

MAX_CHARS = 4000
TOO_MANY = "Too many checks are running. Try again in a few minutes."
POLL_SECONDS = 0.25
PING_SECONDS = 15


class NewCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=MAX_CHARS)
    claim_date: date | None = None

    @field_validator("text")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("the message is empty")
        return value.strip()

    @field_validator("claim_date")
    @classmethod
    def not_in_the_future(cls, value: date | None) -> date | None:
        if value and value > date.today():
            raise ValueError("the date is in the future")
        return value


class NewMediaCheck(NewCheck):
    """The text fields of a multipart check: the text may be empty when files come with it."""

    text: str = Field(default="", max_length=MAX_CHARS)

    @field_validator("text")
    @classmethod
    def not_blank(cls, value: str) -> str:
        return value.strip()


# A cross-site page can send a multipart form without asking first (no CORS preflight), but
# not a custom header. The JSON path is safe already: its content type needs a preflight.
UPLOAD_HEADER = "x-isthisreal"
UPLOAD_SLACK = 64 * 1024  # form fields and multipart boundaries on top of the files


def upload_cap(limits: MediaLimits) -> int:
    return (limits.max_images * limits.max_image_bytes
            + limits.max_audio_files * limits.max_audio_bytes + UPLOAD_SLACK)


async def read_upload(request: Request, limits: MediaLimits):
    """Parse a multipart check without ever holding more than the limits allow: the declared
    length is checked first, then the stream is counted while it is read."""
    if request.headers.get(UPLOAD_HEADER) != "1":
        raise HTTPException(403, "Uploads must come from the IsThisReal page.")
    cap = upload_cap(limits)
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > cap:
        raise HTTPException(413, "The files are too large.")

    async def capped():
        seen = 0
        async for chunk in request.stream():
            seen += len(chunk)
            if seen > cap:
                raise HTTPException(413, "The files are too large.")
            yield chunk

    parser = MultiPartParser(request.headers, capped(),
                             max_files=limits.max_images + limits.max_audio_files, max_fields=4)
    try:
        return await parser.parse()
    except MultiPartException as exc:
        raise HTTPException(422, f"The upload could not be read ({exc.message}).") from None


def store_files(files: list[UploadFile], folder: Path, limits: MediaLimits) -> list[MediaItem]:
    """Type each file by its content (never its name or declared type), check the limits,
    and save it under a generated name. Raises HTTPException (4xx)."""
    typed = []
    for f in files:
        f.file.seek(0)
        kind_key = media_agent.sniff(f.file.read(32))
        if kind_key is None:
            raise HTTPException(415, "This file type is not supported. Use PNG, JPEG or WebP "
                                     "images, or MP3, WAV, M4A or MP4 audio/video.")
        f.file.seek(0, os.SEEK_END)
        typed.append((f, kind_key, f.file.tell()))
    items = [MediaItem(kind=media_agent.ALLOWED[k][0], path="-", mime=media_agent.ALLOWED[k][1])
             for _, k, _ in typed]
    try:
        media_agent.check_limits(items, limits, sizes=[size for _, _, size in typed])
    except media_agent.MediaTooLarge as exc:
        raise HTTPException(413, str(exc)) from None
    except media_agent.MediaRejected as exc:
        raise HTTPException(422, str(exc)) from None
    folder.mkdir(parents=True, exist_ok=True)
    stored = []
    for n, ((f, kind_key, _), item) in enumerate(zip(typed, items, strict=True)):
        path = folder / f"{n}_{uuid4().hex[:12]}.{kind_key}"
        f.file.seek(0)
        with path.open("wb") as out:
            shutil.copyfileobj(f.file, out)
        shown = path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path
        stored.append(item.model_copy(update={"path": str(shown)}))
    return stored


class ReviewIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: str = Field(pattern="^(approve|edit|reject)$")
    labels: dict[str, Label] = Field(default_factory=dict, max_length=20)
    note: str = Field(default="", max_length=2000)
    reviewer: str = Field(default="reviewer", max_length=80)


def config_problem() -> str | None:
    """Why no check can work with this .env, or None. Never includes a value from it."""
    if not os.getenv("OPENAI_API_KEY"):
        return "OPENAI_API_KEY is empty in .env."
    base_url = os.getenv("OPENAI_BASE_URL") or ""
    if base_url and not base_url.startswith(("https://", "http://")):
        return ("OPENAI_BASE_URL in .env is not a web address. Leave it empty for "
                "api.openai.com, or set the gateway's https:// address.")
    return None


def create_app(manager: RunManager | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # People paste live posts: search the web, not the AVeriTeC knowledge store.
        os.environ["LOCAL_SEARCH"] = "false"
        if not os.getenv("OPENAI_BASE_URL"):  # the OpenAI client takes "" as the address
            os.environ.pop("OPENAI_BASE_URL", None)
        app.state.manager = manager or RunManager()
        yield

    app = FastAPI(title="IsThisReal", lifespan=lifespan)
    # Other host names are refused, so a web page cannot reach this server by DNS rebinding.
    app.add_middleware(TrustedHostMiddleware,
                       allowed_hosts=["localhost", "127.0.0.1", "testserver"])

    def find(request: Request, run_id: str) -> Run:
        try:
            return request.app.state.manager.get(run_id)
        except RunNotFound:
            raise HTTPException(404, "There is no check with this id.") from None

    @app.get("/api/health")
    def health() -> dict:
        return {
            "ok": config_problem() is None, "problem": config_problem(),
            "model": llm.default_model(),
            "web_search_key": bool(os.getenv("TAVILY_API_KEY")),
            "langsmith": llm.langsmith_enabled(),
            "audio": media_agent.audio_available(),
            "media_limits": load_budgets().media.model_dump(include={
                "max_images", "max_image_mb", "max_audio_files", "max_audio_mb",
                "max_audio_seconds"}),
        }

    @app.get("/api/checks")
    def list_checks(request: Request) -> list[dict]:
        return [run.summary() for run in request.app.state.manager.list()]

    @app.post("/api/checks", status_code=201)
    async def create_check(request: Request) -> dict:
        """JSON {text, claim_date} as before, or multipart with files (images, audio)."""
        manager: RunManager = request.app.state.manager
        multipart = request.headers.get("content-type", "").startswith("multipart/form-data")
        try:
            if not multipart:
                try:
                    raw = await request.json()
                except ValueError:
                    raw = None
                if request.headers.get("content-type", "").split(";")[0] != "application/json":
                    raw = None  # a cross-site form cannot send JSON without a preflight
                body = NewCheck.model_validate(raw)
        except ValidationError as exc:
            raise RequestValidationError(exc.errors()) from None
        if problem := config_problem():
            raise HTTPException(503, f"{problem} Fix it and restart the server.")
        if not multipart:
            try:
                return manager.create(body.text, body.claim_date).check()
            except TooManyRuns:
                raise HTTPException(429, TOO_MANY) from None

        limits = load_budgets().media
        form = await read_upload(request, limits)
        try:
            files = [f for f in form.getlist("files") if isinstance(f, UploadFile)]
            try:
                fields = NewMediaCheck.model_validate(
                    {"text": form.get("text") or "", "claim_date": form.get("claim_date") or None})
            except ValidationError as exc:
                raise RequestValidationError(exc.errors()) from None
            if not fields.text and not files:
                raise HTTPException(422, "Paste a message or add a file.")
            run_id = new_id("run")
            folder = manager.upload_dir(run_id)
            try:
                items = store_files(files, folder, limits)
                if any(i.kind != "image" for i in items) and not media_agent.audio_available():
                    raise HTTPException(501, "Audio and video need faster-whisper on the "
                                             f"server: {media_agent.INSTALL_HINT}")
                return manager.create(fields.text, fields.claim_date, media=items,
                                      run_id=run_id).check()
            except TooManyRuns:
                shutil.rmtree(folder, ignore_errors=True)
                raise HTTPException(429, TOO_MANY) from None
            except BaseException:
                shutil.rmtree(folder, ignore_errors=True)
                raise
        finally:
            await form.close()

    @app.get("/api/checks/{run_id}/media/{n}")
    def get_media(run_id: str, n: int, request: Request) -> FileResponse:
        """Only files of this check, picked by position; never a path from the client."""
        manager: RunManager = request.app.state.manager
        media = find(request, run_id).post.get("media") or []
        if not 0 <= n < len(media):
            raise HTTPException(404, "No such file.")
        path = media_agent.resolve(media[n]["path"]).resolve()
        if not path.is_relative_to(manager.upload_dir(run_id).resolve()) or not path.is_file():
            raise HTTPException(404, "No such file.")
        return FileResponse(path, media_type=media[n]["mime"], headers={
            "Cache-Control": "private, max-age=3600", "X-Content-Type-Options": "nosniff",
            "Content-Disposition": "inline"})

    @app.get("/api/checks/{run_id}")
    def get_check(run_id: str, request: Request) -> dict:
        return find(request, run_id).check()

    @app.get("/api/checks/{run_id}/trace")
    def get_trace(run_id: str, request: Request) -> list[dict]:
        run = find(request, run_id)
        with run.lock:
            return list(run.events)

    @app.get("/api/checks/{run_id}/events")
    async def stream_events(run_id: str, request: Request) -> StreamingResponse:
        run = find(request, run_id)
        seen = request.headers.get("last-event-id", "")  # sent by a browser that reconnects
        start = int(seen) + 1 if seen.isdigit() else 0

        async def stream():
            position, quiet = start, 0.0
            while True:
                events, live = run.events_from(position)
                for i, event in events:
                    yield f"id: {i}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
                    position = i + 1
                if not live or await request.is_disconnected():
                    return
                quiet = 0.0 if events else quiet + POLL_SECONDS
                if quiet >= PING_SECONDS:
                    quiet = 0.0
                    yield ": ping\n\n"  # keeps proxies from closing a quiet connection
                await asyncio.sleep(POLL_SECONDS)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})

    @app.post("/api/checks/{run_id}/review")
    def review_check(run_id: str, body: ReviewIn, request: Request) -> dict:
        find(request, run_id)
        review = HumanReview.model_validate(body.model_dump())
        try:
            return request.app.state.manager.submit_review(run_id, review).check()
        except NotWaitingForReview:
            raise HTTPException(409, "This check is not waiting for review (any more).") \
                from None

    @app.post("/api/checks/{run_id}/baseline", status_code=202)
    def start_baseline(run_id: str, request: Request) -> dict:
        """Run the single-agent baseline on this check's claims, for the side-by-side view.
        The check's JSON then has `baseline` (status "running", later "done" or "failed")."""
        find(request, run_id)
        if request.headers.get("content-type", "").split(";")[0] != "application/json":
            raise HTTPException(415, "Send this request as JSON.")  # not a cross-site form
        if problem := config_problem():
            raise HTTPException(503, f"{problem} Fix it and restart the server.")
        try:
            return request.app.state.manager.start_baseline(run_id).check()
        except NothingToCompare:
            raise HTTPException(409, "This check has no checked claims to compare.") from None
        except BaselineBusy:
            raise HTTPException(409, "The single agent already ran (or is running) on this "
                                     "check.") from None

    return app


app = create_app()


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("WEB_API_PORT", "8000")))


if __name__ == "__main__":
    main()
