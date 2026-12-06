"""All-window ASR checks, gibberish heuristics, language checks, and coverage math."""
from __future__ import annotations

from auditor.asr_signals import (
    ASRThresholds,
    AudibilityClass,
    assess_turn,
    evaluate_asr_signals,
    is_gibberish_text,
)
from auditor.models import Turn
from synth.generator import WORDS


def turn(text="Hello, this is Asha, an automated assistant from the lender.", start=0.0, end=5.0, **overrides):
    payload = dict(
        speaker="agent",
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


def test_late_window_low_confidence_is_not_ignored():
    report = evaluate_asr_signals(
        [
            turn(start=0, end=10),
            turn(text="Please pay the instalment today.", start=40, end=50, asr_conf=0.20),
        ]
    )
    assert 1 in report.inaudible_turn_indices
    assert report.turn_assessments[1].audible is False
    assert "low_asr_conf" in report.turn_assessments[1].reasons
    assert report.coverage == 0.5
    assert report.audibility == AudibilityClass.PARTIAL


def test_late_window_gibberish_after_opening_30s():
    report = evaluate_asr_signals(
        [
            turn(start=0, end=10),
            turn(text=" ".join(WORDS), start=40, end=60, asr_conf=0.4, lang_prob=0.4),
        ]
    )
    assert 1 in report.inaudible_turn_indices
    assert report.turn_assessments[1].failure_kind == "gibberish"
    assert report.coverage < 0.5
    assert report.audibility == AudibilityClass.UNAUDITABLE
    assert report.dominant_reason == "GIBBERISH"


def test_gibberish_heuristic_catches_word_salad_but_not_coherent_speech():
    thresholds = ASRThresholds()
    assert is_gibberish_text(" ".join(WORDS[:16]), thresholds) is True
    assert is_gibberish_text("Hello, this is an automated assistant calling on behalf of the lender about your loan.", thresholds) is False
    assert is_gibberish_text("pay pay pay pay pay pay pay", thresholds) is True
    assert is_gibberish_text("[inaudible] ... [crosstalk]", thresholds) is False  # marker handled by assess_turn


def test_language_supported_set_en_hi_and_tamil_rejected():
    thresholds = ASRThresholds()
    assert thresholds.supported_languages == frozenset({"en", "hi"})
    hi = assess_turn(0, turn(lang="hi", text="Namaste, main Asha hoon, lender ki taraf se."), thresholds)
    assert hi.audible is True
    ta = assess_turn(0, turn(lang="ta", text="Vanakkam, naan Asha."), thresholds)
    assert ta.audible is False
    assert ta.failure_kind == "unsupported_lang"
    assert "unsupported_language:ta" in ta.reasons


def test_language_probability_and_no_speech_thresholds():
    thresholds = ASRThresholds()
    assert "low_lang_prob" in assess_turn(0, turn(lang_prob=0.4), thresholds).reasons
    assert "high_no_speech_prob" in assess_turn(0, turn(no_speech_prob=0.8), thresholds).reasons
    assert "high_compression_ratio" in assess_turn(0, turn(compression_ratio=3.0), thresholds).reasons
    assert "low_compression_ratio" in assess_turn(0, turn(compression_ratio=0.8), thresholds).reasons


def test_coverage_math_and_class_boundaries():
    eight_of_ten = evaluate_asr_signals(
        [
            turn(start=0, end=8),
            turn(text="[crosstalk]", start=8, end=10, asr_conf=0.1, no_speech_prob=0.9, compression_ratio=0.8),
        ]
    )
    assert eight_of_ten.total_duration_s == 10.0
    assert eight_of_ten.audible_duration_s == 8.0
    assert eight_of_ten.coverage == 0.8
    assert eight_of_ten.audibility == AudibilityClass.PARTIAL

    four_of_ten = evaluate_asr_signals(
        [
            turn(start=0, end=4),
            turn(text="[crosstalk]", start=4, end=10, asr_conf=0.1, no_speech_prob=0.9, compression_ratio=0.8),
        ]
    )
    assert four_of_ten.coverage == 0.4
    assert four_of_ten.audibility == AudibilityClass.UNAUDITABLE

    all_audible = evaluate_asr_signals([turn(start=0, end=10)])
    assert all_audible.coverage == 1.0
    assert all_audible.audibility == AudibilityClass.AUDITABLE


def test_opening_mask_makes_identity_unprovable():
    report = evaluate_asr_signals(
        [
            turn(text="[inaudible]", start=0, end=8, asr_conf=0.1, no_speech_prob=0.9, compression_ratio=0.8),
            turn(speaker="borrower", text="Hello?", start=8, end=10),
            turn(text="Could you confirm your date of birth?", start=10, end=15),
        ]
    )
    assert "agent_identity_disclosure" in report.unprovable_policies
    assert report.audibility in {AudibilityClass.PARTIAL, AudibilityClass.UNAUDITABLE}
