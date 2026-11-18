"""Offline tests for the judge prompt rules: sub-judge instructions, Main Judge input."""

from src.agents import main_judge as mj
from src.agents import sub_judge as sj
from src.agents.refs import EvidenceRefs
from src.schemas import (
    LABELS,
    Claim,
    ClaimResult,
    DebateResult,
    EvidenceQuote,
    EvidenceReview,
    SubJudgeVerdict,
)


def EV(eid, stance):
    return EvidenceQuote(evidence_id=eid, claim_id="clm1", claim_text="c", quote="q",
                         url=f"https://www.{eid.replace('_', '')}.com/x", stance=stance,
                         note="n", found_by="supporter", round=1, source_tool="web_search",
                         backend="fake", query="q")


def REV(eid, stance):
    return EvidenceReview(evidence_id=eid, relevance="direct", stance=stance,
                          reliability="reliable", note="n")


def RESULT(reader, judge, key):
    """Quotes ev_1..ev_n with the Reader's stances; `judge` is the sub-judge's stances."""
    ids = [f"ev_{i}" for i in range(len(reader))]
    weights = {k: 0 for k in LABELS} | {"Supported": 100}
    return ClaimResult(
        claim=Claim(claim_id="clm1", post_id="p", text="claim", original_span="x", rank=0),
        debate=DebateResult(claim_id="clm1", claim_text="claim", turns=[],
                            evidence=[EV(i, s) for i, s in zip(ids, reader, strict=True)],
                            stop_reason="max_rounds", rounds_completed=2),
        sub_verdict=SubJudgeVerdict(
            claim_id="clm1", claim_text="claim",
            evidence_review=[REV(i, s) for i, s in zip(ids, judge, strict=True)],
            stronger_side="supporter", reasoning="ok", weights=weights, top_label="Supported",
            key_evidence_ids=[ids[k] for k in key], side_label_mismatch=False,
            decided_by="llm", stop_reason="max_rounds"))


def main_input(result):
    refs = EvidenceRefs(result.debate.evidence)
    return mj.build_input([result], refs, "2024-01-01")


def test_sub_judge_prompt_has_new_rules():
    text = sj.INSTRUCTIONS
    assert "If you change the Reader's stance, say why in the note." in text
    assert "numbers:" in text and "within about 10%" in text
    assert '"63 million" does not confirm "45 million"' in text
    assert "Several independent, reliable sources that agree with the claim outweigh" in text
    assert "One differing figure alone is not enough for Refuted" in text


def test_number_and_source_agreement_rules_in_both_prompts():
    from src.baselines import single_agent as sa
    rules = [
        'numbers: a claim that says "about", "approximately", "around" or uses a round number '
        "is confirmed by a figure close to it (within about 10%). \"Fewer than 7 million\" or "
        '"6.96 million" confirms "about 7 million"; "63 million" does not confirm "45 '
        'million". Only a clearly different figure contradicts it.',
        "Several independent, reliable sources that agree with the claim outweigh one source "
        "that differs. One differing figure alone is not enough for Refuted: choose "
        "Supported, or Conflicting if the differing source is at least as reliable as the "
        "agreeing ones.",
    ]
    for prompt in (sj.INSTRUCTIONS, sa.VERDICT_INSTRUCTIONS):
        text = " ".join(prompt.split())
        for rule in rules:
            assert rule in text


def test_main_judge_prompt_has_reversal_rule():
    assert "reversed the Reader's stance on key evidence, re-read" in mj.INSTRUCTIONS
    assert "concrete reason" in mj.INSTRUCTIONS


def test_main_input_shows_reader_stance():
    text = main_input(RESULT(["supports", "context"], ["supports", "refutes"], key=[0]))
    assert 'stance="supports" reader_stance="supports"' in text
    assert 'stance="refutes" reader_stance="context"' in text


def test_reversal_note_on_key_evidence_both_directions():
    text = main_input(RESULT(["supports", "refutes", "supports"],
                             ["refutes", "supports", "supports"], key=[0, 1, 2]))
    assert "Note: the sub-judge reversed the Reader's stance on key evidence E1, E2." in text


def test_no_note_for_context_changes():
    text = main_input(RESULT(["context", "supports"], ["supports", "context"], key=[0, 1]))
    assert "reversed" not in text


def test_no_note_for_non_key_quotes():
    text = main_input(RESULT(["supports", "supports"], ["supports", "refutes"], key=[0]))
    assert "reversed" not in text
