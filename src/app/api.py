"""Web API for the front end in web/ (contract: web/src/api/types.ts).

    uv run python -m src.app.api                 # http://127.0.0.1:8000
    cd web && VITE_USE_MOCK=false npm run dev    # the UI, talking to it through the Vite proxy

    GET  /api/health                  is it configured? (never any key values)
    GET  /api/checks                  summaries, newest first
    POST /api/checks                  {text, claim_date} -> starts a run in the background
    GET  /api/checks/{id}             one check, with its result once there is one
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
from contextlib import asynccontextmanager
from datetime import date

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from src import llm
from src.app.runs import NotWaitingForReview, Run, RunManager, RunNotFound, TooManyRuns
from src.schemas import HumanReview, Label

MAX_CHARS = 4000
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
        }

    @app.get("/api/checks")
    def list_checks(request: Request) -> list[dict]:
        return [run.summary() for run in request.app.state.manager.list()]

    @app.post("/api/checks", status_code=201)
    def create_check(body: NewCheck, request: Request) -> dict:
        if problem := config_problem():
            raise HTTPException(503, f"{problem} Fix it and restart the server.")
        try:
            return request.app.state.manager.create(body.text, body.claim_date).check()
        except TooManyRuns:
            raise HTTPException(429, "Too many checks are running. Try again in a few "
                                     "minutes.") from None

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

    return app


app = create_app()


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("WEB_API_PORT", "8000")))


if __name__ == "__main__":
    main()
