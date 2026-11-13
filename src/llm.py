"""The one place we talk to the model.

Same pattern as the course labs: the plain OpenAI client pointed at Portkey, the Responses API,
and `client.responses.parse(..., text_format=SomePydanticModel)` for structured output.
Every call is timed, its token usage recorded, and (if a tracer is given) logged to JSONL.

Config comes from .env:
    OPENAI_API_KEY   course key
    OPENAI_BASE_URL  Portkey gateway (empty = api.openai.com)
    REAL_MODEL       default model name, in whatever form the gateway expects
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Generic, TypeVar

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

from src.schemas import TraceEvent, Usage
from src.tracing import Tracer

load_dotenv()

T = TypeVar("T", bound=BaseModel)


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


@lru_cache
def get_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Copy .env.example to .env and fill it in.")
    base_url = os.getenv("OPENAI_BASE_URL") or None
    return OpenAI(api_key=api_key, base_url=base_url)


def parse(
    *,
    agent: str,
    instructions: str,
    input: str,
    text_format: type[T],
    model: str | None = None,
    reasoning_effort: str | None = None,
    tracer: Tracer | None = None,
    run_id: str = "adhoc",
) -> LLMResult[T]:
    """One structured-output call. Returns the validated Pydantic object plus usage.

    reasoning_effort: "minimal" | "low" | "medium" | "high" for reasoning models (gpt-5 family).
    None = the model's default (medium for gpt-5-nano, which is slow: ~2.5K hidden tokens on a
    simple Claim Finder call). Use low/minimal for simple extraction, higher for judges.
    """
    model = model or default_model()
    extra = {"reasoning": {"effort": reasoning_effort}} if reasoning_effort else {}
    start = time.perf_counter()
    try:
        response = get_client().responses.parse(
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
