"""Offline tests for the Claim Finder: a fake client stands in for the API (no key needed)."""

import json
from datetime import date
from types import SimpleNamespace

import pytest

from src import llm
from src.agents import claim_finder
from src.schemas import ClaimFinderOutput, ExtractedClaim, Post
from src.tracing import Tracer


class FakeResponses:
    def __init__(self, parsed):
        self.parsed = parsed
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            id="resp_fake",
            status="completed",
            output_parsed=self.parsed,
            usage=SimpleNamespace(input_tokens=120, output_tokens=40),
        )


@pytest.fixture
def fake_llm(monkeypatch):
    def install(parsed):
        fake = FakeResponses(parsed)
        monkeypatch.setattr(llm, "get_client", lambda: SimpleNamespace(responses=fake))
        return fake
    return install


def _output(n: int) -> ClaimFinderOutput:
    return ClaimFinderOutput(
        claims=[ExtractedClaim(claim=f"claim {i}", original_span=f"span {i}") for i in range(n)],
        skipped=["opinion about the PM"],
    )


def test_returns_claim_records(fake_llm):
    fake = fake_llm(_output(2))
    post = Post(text="some post", claim_date=date(2024, 3, 1))
    claims = claim_finder.find_claims(post)

    assert [c.text for c in claims] == ["claim 0", "claim 1"]
    assert [c.rank for c in claims] == [0, 1]
    assert all(c.post_id == post.post_id and c.claim_date == date(2024, 3, 1) for c in claims)
    sent = fake.calls[0]
    assert sent["text_format"] is ClaimFinderOutput
    assert "Post date: 2024-03-01" in sent["input"] and "<post>" in sent["input"]


def test_enforces_max_claims_in_code(fake_llm):
    fake_llm(_output(6))
    claims = claim_finder.find_claims(Post(text="x"), max_claims=4)
    assert len(claims) == 4


def test_opinion_only_post_gives_no_claims(fake_llm):
    fake_llm(ClaimFinderOutput(claims=[], skipped=["pure opinion"]))
    assert claim_finder.find_claims(Post(text="He is the best leader ever")) == []


def test_writes_trace(fake_llm, tmp_path):
    fake_llm(_output(1))
    tracer = Tracer(tmp_path / "t.jsonl")
    claim_finder.find_claims(Post(text="x"), tracer=tracer, run_id="r1")
    events = [json.loads(line) for line in tracer.path.read_text().splitlines()]
    assert [e["event"] for e in events] == ["llm_call", "claims_found"]
    assert events[0]["input_tokens"] == 120 and events[0]["agent"] == "claim_finder"
    assert events[1]["data"]["skipped"] == ["opinion about the PM"]


def test_no_parsed_output_raises(fake_llm):
    fake_llm(None)
    with pytest.raises(llm.LLMError):
        claim_finder.find_claims(Post(text="x"))


def test_output_schema_is_strict_compatible():
    # The SDK must be able to turn our model into a strict JSON schema for structured outputs.
    from openai.lib._pydantic import to_strict_json_schema
    schema = to_strict_json_schema(ClaimFinderOutput)
    assert schema["additionalProperties"] is False


def test_reasoning_effort_is_sent(fake_llm):
    fake = fake_llm(_output(1))
    claim_finder.find_claims(Post(text="x"))
    assert fake.calls[0]["reasoning"] == {"effort": claim_finder.REASONING_EFFORT}
    claim_finder.find_claims(Post(text="x"), reasoning_effort=None)
    assert "reasoning" not in fake.calls[1]
