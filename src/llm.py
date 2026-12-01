"""The one place we talk to the model.

Same pattern as the course labs: the plain OpenAI client pointed at Portkey, the Responses API,
and `client.responses.parse(..., text_format=SomePydanticModel)` for structured output.
Every call is timed, its token usage recorded, and (if a tracer is given) logged to JSONL.

Config comes from .env:
    OPENAI_API_KEY   course key
    OPENAI_BASE_URL  Portkey gateway (empty = api.openai.com)
    REAL_MODEL       default model name, in whatever form the gateway expects
    MODEL_<AGENT>    optional per-agent override, e.g. MODEL_MAIN_JUDGE, MODEL_SUB_JUDGE
    LANGSMITH_TRACING=true  also send every call to LangSmith (traces/*.jsonl stay the
                     source of truth)
"""

from __future__ import annotations

import contextvars
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Generic, TypeVar

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

from src.schemas import TraceEvent, Usage
from src.tracing import Tracer

load_dotenv()

T = TypeVar("T", bound=BaseModel)

# The SDK default is a 600s timeout with 2 retries, so one stalled call could block a run for
# 30 minutes (seen twice on Nov 16). Slowest healthy call so far: sub-judge at high, ~105s.
TIMEOUT_SECONDS = 120
MAX_RETRIES = 1


class LLMError(RuntimeError):
    """The model returned no usable structured output (refusal, cut-off, bad JSON)."""


@dataclass
class LLMResult(Generic[T]):
    parsed: T
    usage: Usage
    model: str
    latency_ms: float
    response_id: str


def default_model() -> str:
    return os.getenv("REAL_MODEL", "gpt-5-nano")


def model_for(agent: str) -> str:
    """Per-agent model: MODEL_<AGENT> from .env (e.g. MODEL_MAIN_JUDGE), else REAL_MODEL."""
    return os.getenv(f"MODEL_{agent.upper()}") or default_model()


def langsmith_enabled() -> bool:
    return (os.getenv("LANGSMITH_TRACING", "").strip().lower() == "true"
            and bool(os.getenv("LANGSMITH_API_KEY")))


# --------------------------------------------------------------------------------------------
# Call scope: which claim a call belongs to + a token meter for the budget stop.
# A graph node wraps its work in `with llm.scope(claim_id=..., meter=...)`; every parse()
# inside (debaters, Reader, sub-judge) is then counted without passing anything down.
# --------------------------------------------------------------------------------------------


@dataclass
class TokenMeter:
    """Thread-safe token counter (both debaters of a claim add to the same meter)."""

    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    parent: TokenMeter | None = None  # a claim's meter also feeds the post's meter
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, usage: Usage) -> None:
        with self._lock:
            self.input_tokens += usage.input_tokens
            self.output_tokens += usage.output_tokens
            self.calls += 1
        if self.parent is not None:
            self.parent.add(usage)

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


_SCOPE: contextvars.ContextVar[tuple[str | None, TokenMeter | None]] = contextvars.ContextVar(
    "llm_scope", default=(None, None))


@contextmanager
def scope(claim_id: str | None = None, meter: TokenMeter | None = None):
    token = _SCOPE.set((claim_id, meter))
    try:
        yield
    finally:
        _SCOPE.reset(token)


@lru_cache
def _call_slots() -> threading.BoundedSemaphore:
    from src.config import load_budgets

    return threading.BoundedSemaphore(load_budgets().llm.max_concurrent_calls)


@lru_cache
def get_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Copy .env.example to .env and fill it in.")
    base_url = os.getenv("OPENAI_BASE_URL") or None
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=TIMEOUT_SECONDS,
                    max_retries=MAX_RETRIES)
    if langsmith_enabled():
        from langsmith.wrappers import wrap_openai

        client = wrap_openai(client)  # same client; each call also shows up in LangSmith
    return client


def parse(
    *,
    agent: str,
    instructions: str,
    input: str | list[dict],
    text_format: type[T],
    model: str | None = None,
    reasoning_effort: str | None = None,
    tracer: Tracer | None = None,
    run_id: str = "adhoc",
) -> LLMResult[T]:
    """One structured-output call. Returns the validated Pydantic object plus usage.

    reasoning_effort: "minimal" | "low" | "medium" | "high" for reasoning models (gpt-5 family).
    input: a string, or a Responses API message list (e.g. text + `input_image` parts for the
    Media Agent). Images are never logged here; with LangSmith on, the wrapped client sends
    them to LangSmith too.

    None = the model's default (medium for gpt-5-nano, which is slow: ~2.5K hidden tokens on a
    simple Claim Finder call). Use low/minimal for simple extraction, higher for judges.
    """
    model = model or model_for(agent)
    extra = {"reasoning": {"effort": reasoning_effort}} if reasoning_effort else {}
    if langsmith_enabled():  # run name + tags in LangSmith; a no-op for the plain client
        extra["langsmith_extra"] = {"name": agent, "tags": [agent],
                                    "metadata": {"agent": agent, "run_id": run_id}}
    client = get_client()
    start = time.perf_counter()
    try:
        with _call_slots():
            response = client.responses.parse(
                model=model,
                instructions=instructions,
                input=input,
                text_format=text_format,
                **extra,
            )
    except Exception as exc:
        _log(tracer, run_id, agent, model, start, None, status="error", error=repr(exc),
             effort=reasoning_effort)
        raise

    usage = Usage(
        input_tokens=getattr(response.usage, "input_tokens", 0) or 0,
        output_tokens=getattr(response.usage, "output_tokens", 0) or 0,
    )
    meter = _SCOPE.get()[1]
    if meter is not None:
        meter.add(usage)
    parsed = response.output_parsed
    if parsed is None:
        _log(tracer, run_id, agent, model, start, usage, status="error",
             error=f"no parsed output (status={getattr(response, 'status', None)})",
             effort=reasoning_effort)
        raise LLMError(f"{agent}: model returned no structured output")

    latency_ms = _log(tracer, run_id, agent, model, start, usage, effort=reasoning_effort)
    return LLMResult(parsed=parsed, usage=usage, model=model, latency_ms=latency_ms,
                     response_id=response.id)


def _log(tracer, run_id, agent, model, start, usage, status="ok", error=None,
         effort=None) -> float:
    latency_ms = (time.perf_counter() - start) * 1000
    if tracer is not None:
        data = {"reasoning_effort": effort or "default"}
        claim_id = _SCOPE.get()[0]
        if claim_id:
            data["claim_id"] = claim_id
        if error:
            data["error"] = error
        tracer.emit(TraceEvent(
            run_id=run_id, event="llm_call", agent=agent, model=model, status=status,
            latency_ms=round(latency_ms, 1),
            input_tokens=usage.input_tokens if usage else None,
            output_tokens=usage.output_tokens if usage else None,
            data=data,
        ))
    return latency_ms
