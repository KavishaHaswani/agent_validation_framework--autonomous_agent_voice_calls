"""Wrong-language, language-switch, gibberish, and noise-masked opening cases."""
from __future__ import annotations

from auditor.asr_signals import AudibilityClass, evaluate_asr_signals
from auditor.models import CallMetadata, CallRecord, RuleDecision, Turn
from auditor.rules import evaluate_policy, load_policies
from synth.generator import WORDS

POLICIES = {p.policy_id: p for p in load_policies()}


def turn(text, speaker="agent", start=0.0, end=5.0, **overrides):
    payload = dict(
        speaker=speaker,
        text=text,
        start=start,
        end=end,
        asr_conf=0.95,
        lang="en",
        lang_prob=0.99,
        no_speech_prob=0.01,
        compression_ratio=1.5,
    )
    payload.update(overrides)
    return Turn(**payload)


def call(turns):
    return CallRecord(
        call_id="c_asr_edge",
        metadata=CallMetadata(started_at="2026-11-10T11:00:00", lender="Sundaram Finserv", language="en"),
        turns=turns,
    )


def test_wrong_language_tamil_call_is_unsupported():
    report = evaluate_asr_signals(
        [
            turn("Vanakkam, naan Asha pesugiren.", lang="ta", start=0, end=10),
            turn("Aama, sollunga.", speaker="borrower", lang="ta", start=10, end=14),
        ],
        call_language="ta",
    )
    assert report.audibility == AudibilityClass.UNAUDITABLE
    assert report.dominant_reason == "UNSUPPORTED_LANGUAGE"
    assert report.coverage == 0.0


def test_mid_call_language_switch_to_tamil_is_caught():
    report = evaluate_asr_signals(
        [
            turn("Hello, this is an automated assistant from the lender.", start=0, end=3),
            turn("Vanakkam, naan Asha pesugiren. Ungal loan payment.", lang="ta", start=3, end=10),
        ]
    )
    assert 1 in report.inaudible_turn_indices
    assert report.turn_assessments[1].failure_kind == "unsupported_lang"
    assert report.coverage < 0.5
    assert report.dominant_reason == "UNSUPPORTED_LANGUAGE"


def test_gibberish_across_full_call_is_unauditable_gibberish():
    report = evaluate_asr_signals(
        [
            turn(" ".join(WORDS), start=0, end=20, asr_conf=0.3, lang_prob=0.4, compression_ratio=3.1),
            turn(" ".join(reversed(WORDS)), speaker="borrower", start=20, end=25, asr_conf=0.3, lang_prob=0.4),
        ]
    )
    assert report.audibility == AudibilityClass.UNAUDITABLE
    assert report.dominant_reason == "GIBBERISH"


def test_gibberish_after_first_30s_window_is_still_caught():
    report = evaluate_asr_signals(
        [
            turn("Hello, this is an automated assistant from the lender.", start=0, end=20),
            turn(" ".join(WORDS), start=40, end=70, asr_conf=0.3, lang_prob=0.4, compression_ratio=3.1),
        ]
    )
    assert 1 in report.inaudible_turn_indices
    assert report.turn_assessments[1].failure_kind == "gibberish"
    assert report.coverage < 0.5
    assert report.dominant_reason == "GIBBERISH"


def test_noise_masked_opening_makes_identity_unprovable():
    turns = [
        turn("[inaudible] ... [crosstalk]", start=0, end=8, asr_conf=0.1, no_speech_prob=0.9, compression_ratio=0.8),
        turn("Hello?", speaker="borrower", start=8, end=10),
        turn("Could you confirm the last four digits of your number?", start=10, end=16),
    ]
    report = evaluate_asr_signals(turns)
    assert "agent_identity_disclosure" in report.unprovable_policies
    assert evaluate_policy(POLICIES["agent_identity_disclosure"], call(turns), asr_report=report).decision == RuleDecision.UNPROVABLE
    assert report.audibility in {AudibilityClass.PARTIAL, AudibilityClass.UNAUDITABLE}


def test_partial_coverage_is_reported_as_partial_not_auditable():
    report = evaluate_asr_signals(
        [
            turn("Hello, this is an automated assistant from the lender.", start=0, end=9),
            turn("[crosstalk]", start=9, end=10, asr_conf=0.1, no_speech_prob=0.9, compression_ratio=0.8),
        ]
    )
    assert report.coverage == 0.9
    assert report.audibility == AudibilityClass.PARTIAL
    assert report.dominant_reason == "PARTIAL_COVERAGE"
