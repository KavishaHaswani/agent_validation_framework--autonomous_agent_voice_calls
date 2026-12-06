"""ASR signal gate: per-turn quality checks, gibberish heuristic, coverage, and audibility."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml

from .models import LedgerState, ReviewReason, Turn

DEFAULT_POLICIES_PATH = Path(__file__).resolve().parents[2] / "config" / "policies.yaml"

# Common English and romanized Hindi function/domain tokens expected in coherent speech.
COHERENT_FUNCTION_WORDS = frozenset(
    {
        # English function words & conversational fillers
        "i", "me", "my", "we", "our", "you", "your", "he", "him", "his", "she", "her",
        "it", "its", "they", "them", "their", "this", "that", "these", "those",
        "a", "an", "the", "and", "or", "but", "if", "so", "as", "at", "by", "for",
        "from", "in", "into", "of", "on", "to", "with", "about", "after", "before",
        "is", "am", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did",
        "will", "would", "shall", "should", "can", "could", "may", "might", "must",
        "not", "no", "yes", "ok", "okay", "sure", "please", "thank", "thanks",
        "hello", "hi", "sorry", "who", "what", "when", "where", "why", "how",
        "all", "any", "some", "more", "now", "today", "there", "here",
        # Romanized Hindi function words & common loan-collection particles
        "main", "aap", "aapka", "aapki", "aapke", "hum", "humne", "yeh", "woh",
        "ki", "ka", "ke", "ko", "se", "mein", "par", "pe", "tak", "aur", "ya",
        "hai", "hain", "hoon", "ho", "tha", "thi", "the", "kar", "karna", "karenge",
        "nahi", "na", "haan", "ji", "kya", "kab", "kaise", "kyun", "kahan",
        "theek", "bilkul", "dhanyavaad", "namaste", "boliye", "diya", "diye",
        "rupees", "rupaye", "loan", "emi", "payment", "pay", "account", "upi",
    }
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")


class AudibilityClass(str, Enum):
    """Call-level audibility classification before rule/LLM auditing."""

    AUDITABLE = "AUDITABLE"
    PARTIAL = "PARTIAL"
    UNAUDITABLE = "UNAUDITABLE"


AUDITABLE = AudibilityClass.AUDITABLE.value
PARTIAL = AudibilityClass.PARTIAL.value
UNAUDITABLE = AudibilityClass.UNAUDITABLE.value


@dataclass(frozen=True)
class ASRThresholds:
    """Configurable thresholds loaded from config/policies.yaml domain.asr_thresholds."""

    supported_languages: frozenset[str] = frozenset({"en", "hi"})
    min_asr_conf: float = 0.60
    min_lang_prob: float = 0.65
    max_no_speech_prob: float = 0.30
    min_compression_ratio: float = 1.00
    max_compression_ratio: float = 2.60
    unauditable_below_coverage: float = 0.50
    review_below_coverage: float = 0.80
    gibberish_min_tokens: int = 4
    gibberish_min_stopword_ratio: float = 0.10
    garble_markers: tuple[str, ...] = ("[inaudible]", "[crosstalk]", "[unintelligible]", "...")
    opening_window_s: float = 30.0

    @classmethod
    def from_config(cls, path: str | Path = DEFAULT_POLICIES_PATH) -> "ASRThresholds":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        domain = raw.get("domain") or {}
        thr = domain.get("asr_thresholds") or {}
        langs = domain.get("supported_languages") or ["en", "hi"]
        markers = thr.get("garble_markers") or ["[inaudible]", "[crosstalk]", "[unintelligible]", "..."]
        return cls(
            supported_languages=frozenset(str(x).lower() for x in langs),
            min_asr_conf=float(thr.get("min_asr_conf", 0.60)),
            min_lang_prob=float(thr.get("min_lang_prob", 0.65)),
            max_no_speech_prob=float(thr.get("max_no_speech_prob", 0.30)),
            min_compression_ratio=float(thr.get("min_compression_ratio", 1.00)),
            max_compression_ratio=float(thr.get("max_compression_ratio", 2.60)),
            unauditable_below_coverage=float(thr.get("unauditable_below_coverage", 0.50)),
            review_below_coverage=float(thr.get("review_below_coverage", 0.80)),
            gibberish_min_tokens=int(thr.get("gibberish_min_tokens", 4)),
            gibberish_min_stopword_ratio=float(thr.get("gibberish_min_stopword_ratio", 0.10)),
            garble_markers=tuple(str(m).lower() for m in markers),
        )


@dataclass(frozen=True)
class TurnSignalAssessment:
    """Quality assessment of a single transcript turn."""

    turn_index: int
    audible: bool
    duration: float
    failure_kind: Optional[str] = None  # 'unsupported_lang' | 'gibberish' | 'garble'
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class ASRReport:
    """Call-wide ASR audibility decision across every turn/window."""

    audibility: AudibilityClass
    ledger_state: LedgerState
    coverage: float
    total_duration_s: float
    audible_duration_s: float
    dominant_reason: Optional[str] = None
    unprovable_policies: tuple[str, ...] = ()
    review_reasons: tuple[ReviewReason, ...] = ()
    inaudible_turn_indices: tuple[int, ...] = ()
    turn_assessments: tuple[TurnSignalAssessment, ...] = field(default_factory=tuple)

    @property
    def classification(self) -> str:
        """String form used by the benchmark/funnel compatibility layer."""
        return self.audibility.value

    @property
    def masked_turn_indices(self) -> tuple[int, ...]:
        """Turns excluded from rule evaluation because they are inaudible."""
        return self.inaudible_turn_indices

    @property
    def needs_review(self) -> bool:
        return len(self.review_reasons) > 0


def is_gibberish_text(
    text: str,
    thresholds: ASRThresholds,
    low_signal: bool = False,
) -> bool:
    """Heuristic check for ASR-hallucinated word salad or repetitive loops.

    Real English dictionary words are not treated as evidence of meaning.
    Coherence requires function words / digits, or function-word bigrams
    typical of EN/HI collections speech. Content-word salads (e.g. generator
    WORDS) fail that check without an LLM.
    """
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return False

    # High repetition in longer turns (e.g. ASR looping on noise / compression)
    if len(tokens) >= 6:
        counts = Counter(tokens)
        if counts.most_common(1)[0][1] / len(tokens) >= 0.50:
            return True

    fn_hits = sum(1 for tok in tokens if tok in COHERENT_FUNCTION_WORDS or tok.isdigit())
    fn_ratio = fn_hits / len(tokens)

    if len(tokens) >= 2:
        coherent_bigrams = sum(
            1
            for a, b in zip(tokens, tokens[1:])
            if a in COHERENT_FUNCTION_WORDS or b in COHERENT_FUNCTION_WORDS or a.isdigit() or b.isdigit()
        )
        bigram_ratio = coherent_bigrams / (len(tokens) - 1)
    else:
        bigram_ratio = 1.0 if fn_hits else 0.0

    if len(tokens) >= thresholds.gibberish_min_tokens and fn_ratio < thresholds.gibberish_min_stopword_ratio:
        return True
    if (
        len(tokens) >= thresholds.gibberish_min_tokens
        and fn_ratio < 0.15
        and bigram_ratio < thresholds.gibberish_min_stopword_ratio
    ):
        return True

    # Three-plus content words with no function words is word-salad even at high ASR conf
    if len(tokens) >= 3 and fn_hits == 0:
        return True

    # Short turns with zero function words and degraded ASR confidence/lang_prob
    if low_signal and fn_hits == 0:
        return True

    return False


def _has_garble_marker(text: str, thresholds: ASRThresholds) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in thresholds.garble_markers)


def _logprob_to_confidence(raw: Any) -> Optional[float]:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    if value <= 0.0:
        return math.exp(value)
    if value <= 1.0:
        return value
    return None


def _coerce_turn(turn: Turn | dict[str, Any]) -> Turn:
    """Build a Turn, mapping avg_logprob / log_prob onto asr_conf when needed."""
    if isinstance(turn, Turn):
        return turn
    payload = dict(turn)
    if payload.get("asr_conf") is None:
        for key in ("avg_logprob", "log_prob", "logprob"):
            if key in payload and payload[key] is not None:
                conf = _logprob_to_confidence(payload[key])
                if conf is not None:
                    payload["asr_conf"] = conf
                break
    return Turn(**payload)


def _confidence_from_turn(turn: Turn) -> Optional[float]:
    """Return asr_conf, mapping a negative log-prob onto (0, 1] when needed."""
    if turn.asr_conf is not None:
        return turn.asr_conf
    extra = getattr(turn, "model_extra", None) or {}
    raw = extra.get("avg_logprob", extra.get("log_prob", extra.get("logprob")))
    if raw is None:
        return None
    value = float(raw)
    if value <= 0.0:
        return math.exp(value)
    return value if 0.0 <= value <= 1.0 else None


def assess_turn(
    turn_index: int,
    turn: Turn,
    thresholds: ASRThresholds,
    fallback_lang: Optional[str] = None,
) -> TurnSignalAssessment:
    """Evaluate a single turn's language, ASR signals, and gibberish heuristics."""
    reasons: list[str] = []
    lang = (turn.lang or fallback_lang or "").lower() or None
    asr_conf = _confidence_from_turn(turn)

    if lang is not None and lang not in thresholds.supported_languages:
        reasons.append(f"unsupported_language:{lang}")
        return TurnSignalAssessment(
            turn_index=turn_index,
            audible=False,
            duration=turn.duration,
            failure_kind="unsupported_lang",
            reasons=tuple(reasons),
        )

    has_marker = _has_garble_marker(turn.text, thresholds)
    if has_marker:
        reasons.append("garble_marker")

    if turn.no_speech_prob is not None and turn.no_speech_prob > thresholds.max_no_speech_prob:
        reasons.append("high_no_speech_prob")

    if asr_conf is not None and asr_conf < thresholds.min_asr_conf:
        reasons.append("low_asr_conf")

    if turn.lang_prob is not None and turn.lang_prob < thresholds.min_lang_prob:
        reasons.append("low_lang_prob")

    high_compression = (
        turn.compression_ratio is not None
        and turn.compression_ratio > thresholds.max_compression_ratio
    )
    low_compression = (
        turn.compression_ratio is not None
        and turn.compression_ratio < thresholds.min_compression_ratio
    )
    if high_compression:
        reasons.append("high_compression_ratio")
    if low_compression:
        reasons.append("low_compression_ratio")

    low_signal = (
        (asr_conf is not None and asr_conf < thresholds.min_asr_conf)
        or (turn.lang_prob is not None and turn.lang_prob < thresholds.min_lang_prob)
    )
    gibberish = (not has_marker) and (
        high_compression or is_gibberish_text(turn.text, thresholds, low_signal=low_signal)
    )
    if gibberish:
        reasons.append("gibberish_heuristic")

    if not reasons:
        return TurnSignalAssessment(
            turn_index=turn_index,
            audible=True,
            duration=turn.duration,
            failure_kind=None,
            reasons=(),
        )

    # Distinguish garbled audio (LOW_CONFIDENCE) vs. hallucinated word-salad (GIBBERISH)
    is_garble = (
        has_marker
        or "high_no_speech_prob" in reasons
        or "low_compression_ratio" in reasons
    )
    failure_kind = "garble" if is_garble else ("gibberish" if gibberish else "garble")

    return TurnSignalAssessment(
        turn_index=turn_index,
        audible=False,
        duration=turn.duration,
        failure_kind=failure_kind,
        reasons=tuple(reasons),
    )


def evaluate_asr_signals(
    turns: Iterable[Turn | dict[str, Any]],
    call_language: Optional[str] = None,
    thresholds: Optional[ASRThresholds] = None,
) -> ASRReport:
    """Assess ASR quality across every turn/window and classify call audibility."""
    thr = thresholds or ASRThresholds.from_config()
    parsed_turns = [_coerce_turn(t) for t in turns]

    if not parsed_turns:
        return ASRReport(
            audibility=AudibilityClass.UNAUDITABLE,
            ledger_state=LedgerState.UNAUDITABLE,
            coverage=0.0,
            total_duration_s=0.0,
            audible_duration_s=0.0,
            dominant_reason="NO_CONTENT",
        )

    assessments = tuple(
        assess_turn(i, turn, thr, fallback_lang=call_language)
        for i, turn in enumerate(parsed_turns)
    )
    total_dur = sum(a.duration for a in assessments)
    if total_dur <= 0:
        total_dur = float(len(assessments))
        audible_dur = float(sum(1 for a in assessments if a.audible))
    else:
        audible_dur = sum(a.duration for a in assessments if a.audible)
    coverage = round(audible_dur / total_dur, 3)
    inaudible_indices = tuple(a.turn_index for a in assessments if not a.audible)

    # Opening-window agent turns that are masked make identity disclosure unprovable.
    unprovable: list[str] = []
    opening_agent_indices = [
        i for i, t in enumerate(parsed_turns)
        if t.speaker == "agent" and t.start < thr.opening_window_s
    ]
    if opening_agent_indices and any(not assessments[i].audible for i in opening_agent_indices):
        unprovable.append("agent_identity_disclosure")

    if coverage < thr.unauditable_below_coverage:
        dur_by_kind: Counter[str] = Counter()
        for a in assessments:
            if not a.audible and a.failure_kind:
                dur_by_kind[a.failure_kind] += a.duration
        top_kind = dur_by_kind.most_common(1)[0][0] if dur_by_kind else "garble"
        reason_map = {
            "garble": ("LOW_CONFIDENCE", ReviewReason.UNAUDITABLE_LOW_CONFIDENCE),
            "gibberish": ("GIBBERISH", ReviewReason.UNAUDITABLE_GIBBERISH),
            "unsupported_lang": ("UNSUPPORTED_LANGUAGE", ReviewReason.UNAUDITABLE_UNSUPPORTED_LANGUAGE),
        }
        dom_reason, review_reason = reason_map[top_kind]
        return ASRReport(
            audibility=AudibilityClass.UNAUDITABLE,
            ledger_state=LedgerState.UNAUDITABLE,
            coverage=coverage,
            total_duration_s=round(total_dur, 3),
            audible_duration_s=round(audible_dur, 3),
            dominant_reason=dom_reason,
            unprovable_policies=tuple(unprovable),
            review_reasons=(review_reason,),
            inaudible_turn_indices=inaudible_indices,
            turn_assessments=assessments,
        )

    if coverage >= 1.0:
        return ASRReport(
            audibility=AudibilityClass.AUDITABLE,
            ledger_state=LedgerState.AUDITED,
            coverage=1.0,
            total_duration_s=round(total_dur, 3),
            audible_duration_s=round(audible_dur, 3),
            dominant_reason=None,
            unprovable_policies=(),
            review_reasons=(),
            inaudible_turn_indices=(),
            turn_assessments=assessments,
        )

    if inaudible_indices:
        review_reasons: list[ReviewReason] = []
        if unprovable:
            review_reasons.append(ReviewReason.UNPROVABLE_DISCLOSURE)
        if coverage < thr.review_below_coverage:
            review_reasons.append(ReviewReason.LOW_COVERAGE)
        return ASRReport(
            audibility=AudibilityClass.PARTIAL,
            ledger_state=LedgerState.PARTIAL,
            coverage=coverage,
            total_duration_s=round(total_dur, 3),
            audible_duration_s=round(audible_dur, 3),
            dominant_reason="PARTIAL_COVERAGE",
            unprovable_policies=tuple(unprovable),
            review_reasons=tuple(review_reasons),
            inaudible_turn_indices=inaudible_indices,
            turn_assessments=assessments,
        )

    return ASRReport(
        audibility=AudibilityClass.AUDITABLE,
        ledger_state=LedgerState.AUDITED,
        coverage=1.0,
        total_duration_s=round(total_dur, 3),
        audible_duration_s=round(audible_dur, 3),
        dominant_reason=None,
        unprovable_policies=(),
        review_reasons=(),
        inaudible_turn_indices=(),
        turn_assessments=assessments,
    )


def analyze_call(call: Any) -> ASRReport:
    """Assess a normalized call or raw mapping using the ASR gate.

    The benchmark and funnel modules use this call-shaped entry point while the
    underlying implementation works on turns directly.
    """
    if isinstance(call, dict):
        turns = call.get("turns") or []
        metadata = call.get("metadata") or {}
        language = metadata.get("language") if isinstance(metadata, dict) else getattr(metadata, "language", None)
    else:
        turns = getattr(call, "turns", []) or []
        metadata = getattr(call, "metadata", None)
        language = getattr(metadata, "language", None)
    return evaluate_asr_signals(turns, call_language=language)
