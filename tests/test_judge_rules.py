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


def flat(text):
    return " ".join(text.split())


# rules shared by the sub-judge, the single agent's verdict prompt (and the main judge's labels)
SHARED_RULES = [
    "Judge the claim as of its claim date.",
    '(for example "16 consecutive years" when the claim counts all years) is partial and does '
    "not contradict the claim on its own.",
    "Statements by politicians, parties, campaigns or their press offices about their "
    "opponents are claims, not evidence: they show only that someone said it.",
    "Refuted needs a quote that directly contradicts the claim's key point. Do not calculate "
    "or infer a contradiction from quotes that do not address that point. If no quote "
    "addresses it, the label is Not Enough Evidence.",
    "For a claim that someone said something, the question is whether they said it. If no "
    "quote shows whether they said it, the label is Not Enough Evidence, even if related "
    "facts exist.",
    "When figures from different dates disagree, the one closest to the claim date counts "
    "most. Older figures do not contradict a claim about the present.",
]
CONFLICTING = (
    "Conflicting Evidence/Cherrypicking: reliable, relevant evidence about the same time and "
    "place points both ways, or the claim is technically true but misleading because it "
    "leaves out important context (for example it repeats an old statement that was later "
    "reversed).")
SEARCH_RULE = (
    "For numbers and statistics, search for official figures for the exact place and period "
    "of the claim (around the claim date). For a claim that someone said something, search "
    "for the original statement.")


def test_sub_judge_prompt_has_evidence_rules():
    text = flat(sj.INSTRUCTIONS)
    for rule in SHARED_RULES + [CONFLICTING]:
        assert rule in text


def test_single_agent_prompts_have_the_same_rules():
    from src.baselines import single_agent as sa
    verdict = flat(sa.VERDICT_INSTRUCTIONS)
    for rule in SHARED_RULES + [CONFLICTING]:
        assert rule in verdict
    assert "within about 10%" in verdict
    assert "Several independent, reliable sources that agree with the claim outweigh" in verdict
    assert SEARCH_RULE in flat(sa.SEARCH_RULES)
    assert SEARCH_RULE in flat(sa.PLAN_INSTRUCTIONS)


def test_debater_prompt_has_search_rule():
    from src.agents import debater
    for side in ("supporter", "skeptic"):
        assert SEARCH_RULE in flat(debater.instructions_for(side))


def test_main_judge_prompt_rules():
    text = flat(mj.INSTRUCTIONS)
    assert ("If a note says the sub-judge reversed or upgraded the Reader's stance on key "
            "evidence, re-read those quotes against the claim and decide the stance "
            "yourself. This counts as a concrete reason to change the label.") in text
    assert ("Apply the same evidence rules as the sub-judge: quotes about another place or "
            "period, partisan statements about opponents and inferred contradictions count "
            "for little.") in text
    assert ("Do not move a clear sub-judge label to Conflicting or Not Enough Evidence just "
            "because some quotes disagree. Conflicting needs reliable, relevant quotes on "
            "both sides about the same time and place.") in text
    assert CONFLICTING.replace("Conflicting Evidence/Cherrypicking: ", "") in text


def test_main_input_shows_reader_stance():
    text = main_input(RESULT(["supports", "context"], ["supports", "refutes"], key=[0]))
    assert 'stance="supports" reader_stance="supports"' in text
    assert 'stance="refutes" reader_stance="context"' in text


def test_reversal_note_on_key_evidence_both_directions():
    text = main_input(RESULT(["supports", "refutes", "supports"],
                             ["refutes", "supports", "supports"], key=[0, 1, 2]))
    assert "Note: the sub-judge reversed the Reader's stance on key evidence E1, E2." in text


def test_no_reversal_note_for_context_changes():
    text = main_input(RESULT(["context", "supports"], ["supports", "context"], key=[0, 1]))
    assert "reversed" not in text


def test_no_note_for_non_key_quotes():
    text = main_input(RESULT(["supports", "supports"], ["supports", "refutes"], key=[0]))
    assert "reversed" not in text
    text = main_input(RESULT(["context", "context"], ["supports", "refutes"], key=[]))
    assert "upgraded" not in text


def test_upgrade_note_for_context_to_supports_or_refutes_on_key_evidence():
    text = main_input(RESULT(["context", "context", "context", "supports"],
                             ["supports", "refutes", "context", "context"], key=[0, 1, 2, 3]))
    assert ('Note: the sub-judge upgraded Reader "context" quotes to key evidence E1, E2; '
            "check they really address the claim.") in text
    assert "reversed" not in text  # context -> supports/refutes is an upgrade, not a reversal


def test_upgrade_note_skips_non_key_quotes():
    text = main_input(RESULT(["context", "context"], ["supports", "refutes"], key=[1]))
    assert "key evidence E2;" in text and "E1" not in text.split("check they")[0]
