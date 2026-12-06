"""Unit tests for per-turn ASR signals, gibberish, coverage and masking."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from auditor import asr_signals as sig

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "data" / "sample"


def turn(text: str = "Hello, this is Asha, an automated voice assistant.", **overrides):
    data = {
        "speaker": "agent",
        "text": text,
        "start": 0.0,
        "end": 5.0,
        "asr_conf": 0.95,
        "lang": "en",
        "lang_prob": 0.99,
        "no_speech_prob": 0.01,
        "compression_ratio": 1.6,
    }
    data.update(overrides)
    return data


def test_thresholds_are_loaded_from_policy_config():
    thresholds = sig.load_asr_config()
    assert thresholds.min_asr_conf == 0.60
    assert thresholds.min_lang_prob == 0.65
    assert thresholds.max_no_speech_prob == 0.30
    assert thresholds.min_compression_ratio == 1.00
    assert thresholds.max_compression_ratio == 2.60
    assert thresholds.supported_languages == frozenset({"en", "hi"})


def test_good_turn_is_audible():
    assessment = sig.assess_turn(turn())
    assert assessment.audible is True
    assert assessment.reasons == []


@pytest.mark.parametrize(
    "overrides,code",
    [
        ({"asr_conf": 0.30}, "LOW_ASR_CONF"),
        ({"lang_prob": 0.40}, "LOW_LANG_PROB"),
        ({"no_speech_prob": 0.80}, "NO_SPEECH"),
        ({"compression_ratio": 0.50}, "COMPRESSION_LOW"),
    ],
)
def test_each_low_quality_signal_marks_turn_inaudible(overrides, code):
    assessment = sig.assess_turn(turn(**overrides))
    assert assessment.audible is False
    assert code in assessment.codes
    assert sig.LOW_CONFIDENCE in assessment.reasons


def test_unsupported_language_marks_turn_inaudible():
    assessment = sig.assess_turn(turn(lang="ta"))
    assert assessment.audible is False
    assert assessment.unsupported_language is True
    assert assessment.primary_reason == sig.UNSUPPORTED_LANGUAGE


def test_high_compression_ratio_is_gibberish():
    assessment = sig.assess_turn(turn(compression_ratio=3.50))
    assert assessment.audible is False
    assert assessment.gibberish is True
    assert "COMPRESSION_HIGH" in assessment.codes


def test_negative_asr_conf_is_treated_as_log_probability():
    # exp(-0.20) ~= 0.82 -> passes the 0.60 threshold.
    assert sig.assess_turn(turn(asr_conf=-0.20)).audible is True
    # exp(-2.00) ~= 0.135 -> fails.
    assert sig.assess_turn(turn(asr_conf=-2.00)).audible is False
    assert sig.assess_turn(turn(asr_conf=None, avg_log_prob=-0.20)).audible is True


def test_word_salad_gibberish_is_detected_without_llm():
    text = (
        "table river market blue quickly seven garden window paper under bring "
        "yellow because little music engine simple cloud orange answer dinner"
    )
    verdict = sig.detect_gibberish(text)
    assert verdict.is_gibberish is True
    assert verdict.reason == "WORD_SALAD"
    assert sig.is_gibberish(text) is True


def test_coherent_sentences_are_not_gibberish():
    for text in (
        "I will pay the instalment today.",
        "Can you repeat the first option again?",
        "Your loan account is overdue by 54 days.",
        "Pay rupees 3500 today please.",
        "Yes, speaking.",
    ):
        assert sig.is_gibberish(text) is False, text


def test_garble_marker_marks_turn_low_confidence():
    assessment = sig.assess_turn(turn("[inaudible]"))
    assert assessment.audible is False
    assert "GARBLE_MARKER" in assessment.codes
    assert assessment.gibberish is False


def test_repetitive_text_is_gibberish():
    assert sig.is_gibberish("pay pay pay pay pay pay pay pay") is True


def test_coverage_classification_boundaries():
    thresholds = sig.load_asr_config()
    assert sig.classify_coverage(1.0, thresholds) == sig.AUDITABLE
    assert sig.classify_coverage(0.999, thresholds) == sig.PARTIAL
    assert sig.classify_coverage(0.50, thresholds) == sig.PARTIAL
    assert sig.classify_coverage(0.499, thresholds) == sig.UNAUDITABLE
    assert sig.classify_coverage(0.0, thresholds) == sig.UNAUDITABLE


def test_compute_coverage_uses_audible_seconds():
    turns = [turn(start=0.0, end=5.0), turn(start=5.0, end=10.0, asr_conf=0.1)]
    assert sig.compute_coverage(turns) == pytest.approx(0.5)


def test_analyze_call_auditable_partial_and_unauditable():
    good = turn(start=0.0, end=5.0)
    bad = turn(start=5.0, end=10.0, asr_conf=0.1)

    auditable = sig.analyze_call([good])
    assert auditable.classification == sig.AUDITABLE
    assert auditable.coverage == 1.0
    assert auditable.dominant_reason is None

    partial = sig.analyze_call([good, bad])
    assert partial.classification == sig.PARTIAL
    assert partial.coverage == pytest.approx(0.5)

    unauditable = sig.analyze_call(
        [turn(start=0.0, end=2.0), turn(start=2.0, end=12.0, asr_conf=0.1)]
    )
    assert unauditable.classification == sig.UNAUDITABLE
    assert unauditable.dominant_reason == sig.LOW_CONFIDENCE


def test_unauditable_dominant_reason_prefers_longest_masked_duration():
    gibberish = turn(
        start=0.0,
        end=8.0,
        text="table river market blue quickly seven garden window paper",
        asr_conf=0.3,
    )
    low_conf = turn(start=8.0, end=10.0, asr_conf=0.1)
    report = sig.analyze_call([gibberish, low_conf])
    assert report.classification == sig.UNAUDITABLE
    assert report.dominant_reason == sig.GIBBERISH


def test_empty_transcript_is_unauditable_no_content():
    report = sig.analyze_call([])
    assert report.classification == sig.UNAUDITABLE
    assert report.dominant_reason == sig.NO_CONTENT
    assert report.coverage == 0.0


def test_masked_turns_are_identified():
    report = sig.analyze_call(
        [turn(start=0.0, end=5.0), turn(start=5.0, end=10.0, lang="ta")]
    )
    assert report.masked_turn_indices == [1]
    assert report.inaudible_turns == [1]
    assert report.turns[1].masked is True


def test_garbled_opening_makes_identity_disclosure_unprovable():
    report = sig.analyze_call(
        [
            turn(start=0.0, end=5.0, text="[inaudible]"),
            turn(start=5.0, end=10.0, speaker="borrower", text="Yes, speaking."),
            turn(start=10.0, end=20.0, text="I can send you a payment link."),
        ]
    )
    assert report.opening_masked is True
    assert "agent_identity_disclosure" in report.unprovable_policies
    assert sig.opening_window_masked(report) is True


def test_garbled_turn_after_opening_does_not_flag_identity_unprovable():
    report = sig.analyze_call(
        [
            turn(start=0.0, end=5.0),
            turn(start=35.0, end=40.0, text="[crosstalk]"),
        ]
    )
    assert report.opening_masked is False
    assert report.unprovable_policies == []


@pytest.mark.parametrize("split", ["dev", "test"])
def test_sample_calls_match_expected_coverage_classification(split):
    recs = [
        json.loads(line)
        for line in (SAMPLE_DIR / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    expected = {"AUDITED": sig.AUDITABLE, "PARTIAL": sig.PARTIAL}
    for rec in recs:
        report = sig.analyze_call(rec)
        label = rec["labels"]["expected_terminal"]
        if label.startswith("UNAUDITABLE_"):
            assert report.classification == sig.UNAUDITABLE, rec["call_id"]
            if label != "UNAUDITABLE_NO_CONTENT":
                assert label == f"UNAUDITABLE_{report.dominant_reason}", rec["call_id"]
        else:
            assert report.classification == expected[label], rec["call_id"]
