"""Unit tests for per-turn ASR quality, gibberish heuristics, and coverage."""
from __future__ import annotations

from auditor.asr_signals import (
    ASRThresholds,
    AudibilityClass,
    assess_turn,
    evaluate_asr_signals,
    is_gibberish_text,
)
from auditor.models import LedgerState, ReviewReason, Turn
from synth.generator import WORDS

GOOD_ASR = dict(asr_conf=0.95, lang="en", lang_prob=0.99, no_speech_prob=0.02, compression_ratio=1.6)


def _turn(speaker="agent", text="Hello, this is Asha, an automated assistant.", start=0.0, end=4.0, **kw):
    payload = dict(GOOD_ASR, speaker=speaker, text=text, start=start, end=end)
    payload.update(kw)
    return Turn(**payload)


def test_thresholds_load_from_policies_yaml():
    thr = ASRThresholds.from_config()
    assert "en" in thr.supported_languages and "hi" in thr.supported_languages
    assert thr.min_asr_conf == 0.60
    assert thr.max_compression_ratio == 2.60
    assert thr.unauditable_below_coverage == 0.50


def test_gibberish_catches_generator_word_salad_without_llm():
    thr = ASRThresholds()
    salad = " ".join(WORDS[:12])
    assert is_gibberish_text(salad, thr) is True
    coherent = "Hello, this is Asha, an automated assistant calling on behalf of the lender about your loan."
    assert is_gibberish_text(coherent, thr) is False


def test_gibberish_repetition_and_garble_markers():
    thr = ASRThresholds()
    assert is_gibberish_text("pay pay pay pay pay pay pay pay", thr) is True
    garbled = assess_turn(0, _turn(text="[inaudible] ... the ... uh", asr_conf=0.2, no_speech_prob=0.7, compression_ratio=0.9), thr)
    assert garbled.audible is False
    assert garbled.failure_kind == "garble"


def test_per_turn_thresholds_lang_conf_speech_compression():
    thr = ASRThresholds()
    low_conf = assess_turn(0, _turn(asr_conf=0.4), thr)
    assert low_conf.audible is False
    assert "low_asr_conf" in low_conf.reasons

    low_lang = assess_turn(0, _turn(lang_prob=0.4), thr)
    assert "low_lang_prob" in low_lang.reasons

    no_speech = assess_turn(0, _turn(no_speech_prob=0.9, text="[inaudible]"), thr)
    assert "high_no_speech_prob" in no_speech.reasons

    high_cr = assess_turn(0, _turn(compression_ratio=3.5, text=" ".join(WORDS[:8])), thr)
    assert "high_compression_ratio" in high_cr.reasons
    assert high_cr.failure_kind == "gibberish"

    tamil = assess_turn(0, _turn(lang="ta", text="Vanakkam, naan Asha"), thr)
    assert tamil.failure_kind == "unsupported_lang"
    assert tamil.audible is False


def test_avg_logprob_maps_onto_asr_conf_threshold():
    report = evaluate_asr_signals(
        [
            {
                "speaker": "agent",
                "text": "Hello, this is Asha, an automated assistant from the lender.",
                "start": 0.0,
                "end": 5.0,
                "avg_logprob": -1.5,
                "lang": "en",
                "lang_prob": 0.99,
                "no_speech_prob": 0.01,
                "compression_ratio": 1.6,
            }
        ]
    )
    assert report.inaudible_turn_indices == (0,)
    assert "low_asr_conf" in report.turn_assessments[0].reasons


def test_auditable_requires_coverage_one():
    turns = [
        _turn(start=0, end=5),
        _turn(speaker="borrower", text="Yes, speaking.", start=5.2, end=7.0),
    ]
    report = evaluate_asr_signals(turns, call_language="en")
    assert report.audibility == AudibilityClass.AUDITABLE
    assert report.coverage == 1.0
    assert report.ledger_state == LedgerState.AUDITED
    assert report.dominant_reason is None


def test_partial_and_unauditable_coverage_classes():
    audible = _turn(start=0, end=10, text="Hello, this is Asha, an automated assistant from Sundaram Finserv.")
    garbled = _turn(start=10, end=12, text="[crosstalk]", asr_conf=0.2, no_speech_prob=0.8, compression_ratio=0.9)
    partial = evaluate_asr_signals([audible, garbled])
    assert 0.50 <= partial.coverage < 1.0
    assert partial.audibility == AudibilityClass.PARTIAL
    assert partial.ledger_state == LedgerState.PARTIAL
    assert 1 in partial.inaudible_turn_indices

    mostly_bad = evaluate_asr_signals(
        [
            _turn(start=0, end=2, text="[inaudible]", asr_conf=0.1, no_speech_prob=0.9, compression_ratio=0.8),
            _turn(start=2, end=12, text="[crosstalk]", asr_conf=0.1, no_speech_prob=0.9, compression_ratio=0.8),
            _turn(start=12, end=13, text="Okay, I can pay today."),
        ]
    )
    assert mostly_bad.coverage < 0.50
    assert mostly_bad.audibility == AudibilityClass.UNAUDITABLE
    assert mostly_bad.dominant_reason == "LOW_CONFIDENCE"
    assert ReviewReason.UNAUDITABLE_LOW_CONFIDENCE in mostly_bad.review_reasons


def test_unauditable_gibberish_and_unsupported_language_reasons():
    salad = " ".join(WORDS)
    gib = evaluate_asr_signals(
        [
            _turn(start=0, end=20, text=salad, asr_conf=0.3, lang_prob=0.4, compression_ratio=3.0),
            _turn(start=20, end=22, text="Yes.", speaker="borrower", asr_conf=0.3, lang_prob=0.4),
        ]
    )
    assert gib.audibility == AudibilityClass.UNAUDITABLE
    assert gib.dominant_reason == "GIBBERISH"

    ta = evaluate_asr_signals(
        [
            _turn(start=0, end=10, text="Vanakkam naan Asha", lang="ta", asr_conf=0.9, lang_prob=0.99),
            _turn(start=10, end=12, text="Aama", speaker="borrower", lang="ta", asr_conf=0.9, lang_prob=0.99),
        ],
        call_language="ta",
    )
    assert ta.dominant_reason == "UNSUPPORTED_LANGUAGE"
    assert ReviewReason.UNAUDITABLE_UNSUPPORTED_LANGUAGE in ta.review_reasons


def test_signals_apply_after_first_30s_not_only_opening_window():
    opening = _turn(start=0, end=8, text="Hello, this is Asha, an automated assistant from Sundaram Finserv.")
    later_salad = _turn(start=40, end=80, text=" ".join(WORDS), asr_conf=0.25, lang_prob=0.4, compression_ratio=3.1)
    report = evaluate_asr_signals([opening, later_salad])
    assert 1 in report.inaudible_turn_indices
    assert report.turn_assessments[1].failure_kind == "gibberish"
    assert report.coverage < 1.0


def test_opening_garbled_marks_identity_disclosure_unprovable():
    report = evaluate_asr_signals(
        [
            _turn(start=0, end=8, text="[inaudible]", asr_conf=0.15, no_speech_prob=0.7, compression_ratio=0.9),
            _turn(speaker="borrower", start=8.2, end=10, text="Hello?"),
            _turn(start=10.5, end=16, text="For security, could you confirm the last four digits of your number?"),
        ]
    )
    assert "agent_identity_disclosure" in report.unprovable_policies
    assert 0 in report.inaudible_turn_indices
    assert report.audibility in {AudibilityClass.PARTIAL, AudibilityClass.UNAUDITABLE}


def test_empty_call_is_unauditable_no_content():
    report = evaluate_asr_signals([])
    assert report.audibility == AudibilityClass.UNAUDITABLE
    assert report.dominant_reason == "NO_CONTENT"
    assert report.coverage == 0.0


def test_hindi_coherent_speech_is_audible():
    turn = _turn(
        lang="hi",
        text="Namaste, main Asha hoon, lender ki taraf se baat karne wali ek automated voice assistant.",
    )
    assessment = assess_turn(0, turn, ASRThresholds(), fallback_lang="hi")
    assert assessment.audible is True
