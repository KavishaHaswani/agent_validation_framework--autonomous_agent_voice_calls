"""Per-turn ASR quality checks, gibberish detection, coverage, and masking.

The auditor never trusts a transcript blindly.  Every turn is checked against
the ASR thresholds in ``config/policies.yaml`` and a deterministic gibberish
heuristic.  Turns that fail are marked inaudible, coverage is computed from the
audible share of the call, and the call is classified as AUDITABLE, PARTIAL or
UNAUDITABLE.  No LLM is involved.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml

# ------------------------------------------------------------------ constants
AUDITABLE = "AUDITABLE"
PARTIAL = "PARTIAL"
UNAUDITABLE = "UNAUDITABLE"

LOW_CONFIDENCE = "LOW_CONFIDENCE"
GIBBERISH = "GIBBERISH"
UNSUPPORTED_LANGUAGE = "UNSUPPORTED_LANGUAGE"
NO_CONTENT = "NO_CONTENT"

_REASON_PRIORITY = (UNSUPPORTED_LANGUAGE, GIBBERISH, LOW_CONFIDENCE)

DEFAULT_POLICIES_PATH = Path(__file__).resolve().parents[2] / "config" / "policies.yaml"

DEFAULT_SUPPORTED_LANGUAGES = ("en", "hi")
DEFAULT_GARBLE_MARKERS = (
    "[inaudible]",
    "[crosstalk]",
    "[unintelligible]",
    "...",
)

# ------------------------------------------------------------------ word lists
# Function words.  A coherent sentence contains several of these; a random
# content-word salad contains almost none.
_STOPWORDS = frozenset(
    """
    a an the is are was were am be been being to of in on at by for with from
    and or but if then so as that this these those it its i you he she we they
    me him her us them my your his their our mine yours do does did have has had
    will would can could should shall may might must not no yes okay ok please
    thanks thank hello hi bye goodbye what when where who why how which there
    here now just also very really about into over under again more most some
    any all each every other such only own same than too s t don doesn isn aren
    wasn weren won wouldn couldn shouldn ll re ve d m because while although
    though since until unless whether either neither nor yet
    """.split()
)

# Romanised Hindi/Tamil function words used by the synthetic generator.
_HI_STOPWORDS = frozenset(
    """
    hai hoon ho hoga hui hu ka ki ke ko se mein main aap aapka aapki aapko kya
    nahi na toh to aur bhi yeh ye woh wo kar karna karenge kiya kijiye raha rahi
    rahe par tak liye kuch ek jo is us apna apni sab koi mat phir ji haan
    dijiye bhej bharenge bharna lagega milega samajh bilkul theek dhanyavaad
    namaste boliye kyun aisa baat karein rahi hoon mujhe yaad raha dunga dungi
    kaise tareeka dobara bata ek baar phir se confirm loon ki tak
    """.split()
)

# Common English words.  Used only to decide whether a token sequence is made
# of dictionary words (word salad) or contains names/domain terms we cannot
# judge.  The synthetic gibberish vocabulary is included deliberately.
_COMMON_WORDS = frozenset(
    """
    table river market blue quickly seven garden window paper under bring yellow
    because little music engine simple cloud orange answer dinner bridge school
    happy number forest metal silver winter friend ocean thought carry moment
    paint stone travel mirror coffee season planet signal button castle dozen
    anchor velvet harvest lantern shadow
    time year people way day man thing woman life child world school state family
    student group country problem hand part place case week company system
    program question work government number night point home water room mother
    area money story fact month lot right study book eye job word business issue
    side kind head house service friend father power hour game line end member
    law car city community name president team minute idea kid body information
    back parent face others level office door health person art war history
    party result change morning reason research girl guy moment air teacher
    force education foot boy age policy process music market sense nation plan
    college interest death experience effect use class control care field
    development role effort rate heart drug show leader light voice wife police
    mind price report decision son view relationship town road arm difference
    value building action model season society tax director position player
    record paper space ground form event official matter center couple site
    project activity star table need court oil situation cost industry figure
    street image phone data picture practice piece land product doctor wall
    patient worker news test movie north love support technology step baby
    computer type attention draw film tree source organization hair century
    evidence window culture chance brother energy period course summer plant
    opportunity term letter condition choice rule daughter administration south
    husband congress floor campaign material population economy hospital church
    close thousand risk current fire future wrong involve defense anyone increase
    security bank myself certainly west sport board subject officer private rest
    behavior deal performance fight throw top quickly past goal second bed order
    author fill represent focus foreign drop blood upon agency push nature color
    recently store reduce sound note fine near movement page enter share common
    poor natural race concern series significant similar hot language usually
    response dead rise animal factor decade article shoot east save seven artist
    away scene stock career despite central eight thus treatment beyond happy
    exactly protect approach lie size dog fund serious occur media ready sign
    thought list individual simple quality pressure accept answer hard resource
    identify left meeting determine prepare disease whatever success argue cup
    particularly amount ability staff recognize indicate character growth loss
    degree wonder attack herself region television box training pretty trade deal
    election everybody physical lay general feeling standard bill message fail
    outside arrive analysis benefit sex forward lawyer present section
    environmental glass skill sister professor operation financial crime stage ok
    compare authority miss design sort act ten knowledge gun station blue state
    strategy clearly discuss indeed force truth song example democratic check
    environment leg dark various rather laugh guess executive set study prove
    hang entire rock forget claim remove manager enjoy network legal religious
    cold final main science green memory card above seat cell establish nice
    trial expert spring firm radio visit management avoid imagine tonight baby
    huge ball finish yourself theory impact respond statement maintain charge
    popular traditional onto reveal direction weapon employee cultural contain
    peace pain apply measure wide shake fly interview manage chair fish
    particular camera structure politics perform bit weight suddenly discover
    candidate production treat trip evening affect inside conference unit best
    style adult worry range mention deep edge specific writer trouble necessary
    throughout challenge fear shoulder institution middle sea dream bar beautiful
    property instead improve stuff detail method sign somebody magazine hotel
    soldier reflect heavy sexual bag heat marriage tough sing surface purpose
    exist pattern whom skin agent owner machine gas ahead generation commercial
    address cancer item reality coach yard beat violence total tend investment
    discussion finger garden notice collection modern task partner positive
    civil kitchen consumer shot budget wish painting scientist safe agreement
    capital mouth nor victim newspaper responsibility smile attorney score
    account interesting audience rich dinner vote western relate travel debate
    prevent citizen majority none front born admit senior assume wind key
    professional mission fast alone customer suffer speech successful option
    participant southern fresh eventually forest video global reform access
    restaurant judge publish relation release bird opinion credit critical corner
    concerned recall version stare safety effective neighborhood original troop
    income directly hurt species immediately track basic strike sky freedom
    absolutely plane nobody achieve object attitude labor refer concept client
    powerful perfect nine therefore conduct announce conversation examine touch
    please attend completely variety sleep turn involved investigation nuclear
    researcher press conflict spirit replace British encourage argument camp
    brain feature afternoon weekend dozen possibility along insurance department
    battle beginning date generally African very sorry crisis complete fan stick
    define easily through hole element vision status normal Chinese ship solution
    stone slowly scale university introduce driver attempt park spot lack ice
    boat drink sun distance wood handle truck mountain survey supposed tradition
    winter village Soviet refuse sales roll communication run screen gain resident
    hide gold club future farm potential European presence independent district
    shape reader contract crowd Christian express apartment willing strength
    previous band obviously horse interested target prison ride guard terms
    demand reporter deliver text input share tool wild vehicle observe flight
    facility understanding average emerge advantage quick leadership earn pound
    basis bright operate guest sample contribute tiny block protection settle
    feed collect additional highly identity title mostly lesson faith river
    promote living count unless marry tomorrow technique path ear shop folk
    principle survive lift border competition jump gather limit fit cry equipment
    worth associate critic warm aspect insist failure annual French Christmas
    comment responsible affair procedure regular spread chairman baseball soft
    ignore egg measure belief demonstrate anybody murder gift religion review
    editor engagement coffee document speed cross influence anyway threaten
    commit female youth wave move afraid quarter background native broad
    wonderful deny apparently slightly reaction twice suit perspective growing
    blow construction intelligence destroy cook connection burn shoe grade
    context committee hey mistake location clothes Indian quiet dress promise
    aware neighbor function bone active extend chief combine wine below cool
    voter mean demand learning bus hell dangerous remind moral United category
    relatively victory academic internet healthy negative following historical
    medicine tour depend photo finding grab direct classroom contact justice
    participate daily fair pair famous exercise knee flower tape hire familiar
    appropriate supply fully cut actor birth search tie democracy eastern primary
    yesterday circle device progress bottom island exchange clean studio train
    lady colleague organization ought afford agent
    """.split()
)

_DICTIONARY = _STOPWORDS | _HI_STOPWORDS | _COMMON_WORDS

# A handful of coherent English bigrams.  Random word salad rarely forms one.
_COMMON_BIGRAMS = frozenset(
    {
        ("is", "a"),
        ("is", "the"),
        ("is", "not"),
        ("are", "the"),
        ("are", "you"),
        ("of", "the"),
        ("of", "your"),
        ("to", "the"),
        ("to", "your"),
        ("in", "the"),
        ("on", "the"),
        ("at", "the"),
        ("for", "the"),
        ("with", "the"),
        ("from", "the"),
        ("and", "the"),
        ("that", "is"),
        ("this", "is"),
        ("it", "is"),
        ("i", "am"),
        ("i", "can"),
        ("i", "will"),
        ("you", "can"),
        ("you", "will"),
        ("you", "are"),
        ("we", "will"),
        ("we", "can"),
        ("can", "you"),
        ("do", "you"),
        ("will", "be"),
        ("will", "not"),
        ("not", "be"),
        ("have", "to"),
        ("need", "to"),
        ("want", "to"),
        ("going", "to"),
        ("would", "you"),
        ("could", "you"),
        ("please", "confirm"),
        ("thank", "you"),
        ("no", "problem"),
        ("how", "are"),
        ("what", "is"),
        ("why", "did"),
        ("when", "can"),
    }
)

_DOMAIN_WORDS = frozenset(
    """
    loan loans payment payments pay paid rupees rupee amount amounts instalment
    instalments installment installments due overdue emi bank account credit
    borrower lender lending collections collection upi link number mobile date
    days day week month today tomorrow yesterday agent asha finance finserv
    aadhaar pan card interest fee fees balance remaining salary income
    """.split()
)


# ------------------------------------------------------------------ thresholds
@dataclass
class AsrThresholds:
    """Quality thresholds loaded from the ``domain.asr_thresholds`` block."""

    min_asr_conf: float = 0.60
    min_lang_prob: float = 0.65
    max_no_speech_prob: float = 0.30
    min_compression_ratio: float = 1.00
    max_compression_ratio: float = 2.60
    unauditable_below_coverage: float = 0.50
    review_below_coverage: float = 0.80
    gibberish_min_tokens: int = 4
    gibberish_min_stopword_ratio: float = 0.10
    garble_markers: tuple[str, ...] = DEFAULT_GARBLE_MARKERS
    supported_languages: frozenset[str] = frozenset(DEFAULT_SUPPORTED_LANGUAGES)

    @classmethod
    def from_config(cls, domain: Optional[dict[str, Any]] = None) -> "AsrThresholds":
        domain = domain or {}
        cfg = dict(domain.get("asr_thresholds") or {})
        supported = domain.get("supported_languages") or DEFAULT_SUPPORTED_LANGUAGES
        markers = cfg.pop("garble_markers", None) or DEFAULT_GARBLE_MARKERS
        known = {f for f in cls.__dataclass_fields__ if f not in {"garble_markers", "supported_languages"}}
        kwargs = {k: v for k, v in cfg.items() if k in known}
        return cls(
            **kwargs,
            garble_markers=tuple(markers),
            supported_languages=frozenset(str(x).lower() for x in supported),
        )


@lru_cache(maxsize=8)
def _load_domain_cached(path: str) -> dict[str, Any]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return raw.get("domain") or {}


def load_asr_config(path: str | Path | None = None) -> AsrThresholds:
    """Load ASR thresholds from ``config/policies.yaml`` (or a supplied path)."""
    if path is None:
        path = DEFAULT_POLICIES_PATH
    if isinstance(path, dict):
        return AsrThresholds.from_config(path)
    return AsrThresholds.from_config(_load_domain_cached(str(path)))


load_thresholds = load_asr_config


# ------------------------------------------------------------------ helpers
def _field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _turns_of(call: Any) -> list[Any]:
    if call is None:
        return []
    if isinstance(call, (list, tuple)):
        return list(call)
    turns = _field(call, "turns")
    return list(turns or [])


def _duration(turn: Any) -> float:
    start = _field(turn, "start", 0.0) or 0.0
    end = _field(turn, "end", start) or start
    try:
        return max(0.0, float(end) - float(start))
    except (TypeError, ValueError):
        return 0.0


def _as_probability(value: Any) -> Optional[float]:
    """Accept a probability or a (negative) average log-probability."""
    if value is None or isinstance(value, bool):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    if v < 0.0:
        return math.exp(max(v, -745.0))
    return v


def _asr_confidence(turn: Any) -> Optional[float]:
    for key in ("asr_conf", "avg_logprob", "avg_log_prob", "logprob", "log_prob", "asr_logprob", "asr_log_prob"):
        value = _field(turn, key)
        if value is not None:
            return _as_probability(value)
    return None


def _language(turn: Any) -> Optional[str]:
    value = _field(turn, "lang")
    if value is None:
        value = _field(turn, "language")
    if value is None:
        return None
    lang = str(value).strip().lower()
    return lang or None


def _language_supported(lang: Optional[str], supported: Iterable[str]) -> bool:
    if lang is None:
        return True
    base = lang.split("-")[0].split("_")[0]
    return base in {str(s).lower().split("-")[0] for s in supported}


# ------------------------------------------------------------------ gibberish
@dataclass
class GibberishVerdict:
    """Outcome of the deterministic gibberish heuristic."""

    is_gibberish: bool
    reason: Optional[str] = None
    metrics: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:  # allows ``if detect_gibberish(...):``
        return self.is_gibberish

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z]+(?:'[a-zA-Z]+)?", text.lower())


def _garble_marker(text: str, thresholds: AsrThresholds) -> Optional[str]:
    lower = text.lower()
    for marker in thresholds.garble_markers:
        if not marker:
            continue
        if marker == "...":
            # A single ellipsis is normal punctuation; repeated ellipses are noise.
            if lower.count("...") >= 2:
                return marker
        elif marker.lower() in lower:
            return marker
    return None


def detect_gibberish(
    text: str,
    turn: Any = None,
    thresholds: AsrThresholds | None = None,
) -> GibberishVerdict:
    """Return whether ``text`` looks like ASR word-salad rather than speech.

    Signals:
    * garble markers (handled as low confidence, not gibberish);
    * a content-word salad: >= N tokens, almost no function words, no digits,
      domain terms or coherent bigrams;
    * repetitive output: very high compression ratio or low unique-token ratio.

    The word-salad check is applied to English only.  Hindi is supported by the
    domain but its romanised text would otherwise trip an English stopword test.
    """
    thresholds = thresholds or load_asr_config()
    text = text or ""
    tokens = _words(text)
    metrics: dict[str, Any] = {"tokens": len(tokens)}

    cr = _field(turn, "compression_ratio")
    try:
        cr_f = float(cr) if cr is not None else None
    except (TypeError, ValueError):
        cr_f = None

    if cr_f is not None and cr_f > thresholds.max_compression_ratio:
        metrics["compression_ratio"] = cr_f
        return GibberishVerdict(True, "REPETITIVE_COMPRESSION", metrics)

    if len(tokens) < thresholds.gibberish_min_tokens:
        metrics["compression_ratio"] = cr_f
        return GibberishVerdict(False, None, metrics)

    stop_ratio = sum(1 for t in tokens if t in _STOPWORDS or t in _HI_STOPWORDS) / len(tokens)
    dict_ratio = sum(1 for t in tokens if t in _DICTIONARY) / len(tokens)
    unique_ratio = len(set(tokens)) / len(tokens)
    has_digit = bool(re.search(r"\d", text))
    has_domain = any(t in _DOMAIN_WORDS for t in tokens)
    has_bigram = any(
        (tokens[i], tokens[i + 1]) in _COMMON_BIGRAMS for i in range(len(tokens) - 1)
    )
    grammar_count = sum(1 for t in tokens if t in _STOPWORDS or t in _HI_STOPWORDS)

    metrics.update(
        {
            "stopword_ratio": round(stop_ratio, 4),
            "dictionary_ratio": round(dict_ratio, 4),
            "unique_ratio": round(unique_ratio, 4),
            "has_digit": has_digit,
            "has_domain_word": has_domain,
            "has_coherent_bigram": has_bigram,
            "compression_ratio": cr_f,
        }
    )

    if len(tokens) >= 8 and unique_ratio < 0.40:
        return GibberishVerdict(True, "REPETITIVE", metrics)

    lang = _language(turn)
    english = lang is None or lang.split("-")[0].split("_")[0] == "en"
    if not english:
        return GibberishVerdict(False, None, metrics)

    coherent = (
        has_digit
        or has_domain
        or has_bigram
        or (grammar_count >= 2 and stop_ratio >= thresholds.gibberish_min_stopword_ratio)
    )
    if not coherent and dict_ratio >= 0.50:
        return GibberishVerdict(True, "WORD_SALAD", metrics)
    if not coherent and stop_ratio < thresholds.gibberish_min_stopword_ratio:
        return GibberishVerdict(True, "WORD_SALAD", metrics)

    return GibberishVerdict(False, None, metrics)


def is_gibberish(
    text: str,
    turn: Any = None,
    thresholds: AsrThresholds | None = None,
) -> bool:
    """Convenience boolean wrapper around :func:`detect_gibberish`."""
    return detect_gibberish(text, turn=turn, thresholds=thresholds).is_gibberish


# ------------------------------------------------------------------ per turn
@dataclass
class TurnAssessment:
    """Quality assessment for one transcript turn."""

    index: int
    speaker: str
    text: str
    start: float
    end: float
    duration: float
    audible: bool
    reasons: list[str]
    codes: list[str]
    gibberish: bool
    unsupported_language: bool
    low_confidence: bool
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def masked(self) -> bool:
        return not self.audible

    @property
    def primary_reason(self) -> Optional[str]:
        for reason in _REASON_PRIORITY:
            if reason in self.reasons:
                return reason
        return self.reasons[0] if self.reasons else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "speaker": self.speaker,
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "duration": self.duration,
            "audible": self.audible,
            "masked": self.masked,
            "reasons": list(self.reasons),
            "codes": list(self.codes),
            "gibberish": self.gibberish,
            "unsupported_language": self.unsupported_language,
            "low_confidence": self.low_confidence,
            "primary_reason": self.primary_reason,
            "metrics": dict(self.metrics),
        }

    def __getitem__(self, key: str) -> Any:
        if key == "masked":
            return self.masked
        if key == "primary_reason":
            return self.primary_reason
        return getattr(self, key)


def assess_turn(
    turn: Any,
    index: int = 0,
    thresholds: AsrThresholds | None = None,
) -> TurnAssessment:
    """Run every ASR quality check for a single turn."""
    thresholds = thresholds or load_asr_config()
    text = str(_field(turn, "text", "") or "")
    speaker = str(_field(turn, "speaker", "") or "")
    start = float(_field(turn, "start", 0.0) or 0.0)
    end = float(_field(turn, "end", start) or start)
    duration = _duration(turn)

    reasons: list[str] = []
    codes: list[str] = []
    metrics: dict[str, Any] = {}

    asr_conf = _asr_confidence(turn)
    metrics["asr_conf"] = asr_conf
    if asr_conf is not None and asr_conf < thresholds.min_asr_conf:
        _add_reason(reasons, codes, LOW_CONFIDENCE, "LOW_ASR_CONF")

    lang = _language(turn)
    metrics["lang"] = lang
    if not _language_supported(lang, thresholds.supported_languages):
        _add_reason(reasons, codes, UNSUPPORTED_LANGUAGE, "UNSUPPORTED_LANG")

    lang_prob = _field(turn, "lang_prob")
    try:
        lang_prob_f = float(lang_prob) if lang_prob is not None else None
    except (TypeError, ValueError):
        lang_prob_f = None
    metrics["lang_prob"] = lang_prob_f
    if lang_prob_f is not None and lang_prob_f < thresholds.min_lang_prob:
        _add_reason(reasons, codes, LOW_CONFIDENCE, "LOW_LANG_PROB")

    no_speech = _field(turn, "no_speech_prob")
    try:
        no_speech_f = float(no_speech) if no_speech is not None else None
    except (TypeError, ValueError):
        no_speech_f = None
    metrics["no_speech_prob"] = no_speech_f
    if no_speech_f is not None and no_speech_f > thresholds.max_no_speech_prob:
        _add_reason(reasons, codes, LOW_CONFIDENCE, "NO_SPEECH")

    cr = _field(turn, "compression_ratio")
    try:
        cr_f = float(cr) if cr is not None else None
    except (TypeError, ValueError):
        cr_f = None
    metrics["compression_ratio"] = cr_f
    if cr_f is not None:
        if cr_f < thresholds.min_compression_ratio:
            _add_reason(reasons, codes, LOW_CONFIDENCE, "COMPRESSION_LOW")
        elif cr_f > thresholds.max_compression_ratio:
            _add_reason(reasons, codes, GIBBERISH, "COMPRESSION_HIGH")

    marker = _garble_marker(text, thresholds)
    if marker is not None:
        metrics["garble_marker"] = marker
        _add_reason(reasons, codes, LOW_CONFIDENCE, "GARBLE_MARKER")

    gib = detect_gibberish(text, turn=turn, thresholds=thresholds)
    metrics["gibberish"] = gib.metrics
    if gib.is_gibberish:
        _add_reason(reasons, codes, GIBBERISH, gib.reason or "GIBBERISH")

    audible = not reasons
    return TurnAssessment(
        index=index,
        speaker=speaker,
        text=text,
        start=start,
        end=end,
        duration=duration,
        audible=audible,
        reasons=_dedupe(reasons),
        codes=_dedupe(codes),
        gibberish=GIBBERISH in reasons,
        unsupported_language=UNSUPPORTED_LANGUAGE in reasons,
        low_confidence=LOW_CONFIDENCE in reasons,
        metrics=metrics,
    )


def _add_reason(reasons: list[str], codes: list[str], reason: str, code: str) -> None:
    reasons.append(reason)
    codes.append(code)


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def check_turn(
    turn: Any,
    index: int = 0,
    thresholds: AsrThresholds | None = None,
) -> TurnAssessment:
    """Alias for :func:`assess_turn`."""
    return assess_turn(turn, index=index, thresholds=thresholds)


def turn_is_audible(turn: Any, thresholds: AsrThresholds | None = None) -> bool:
    return assess_turn(turn, thresholds=thresholds).audible


# ------------------------------------------------------------------ call level
@dataclass
class AsrReport:
    """Call-level ASR quality report."""

    turns: list[TurnAssessment]
    coverage: float
    classification: str
    dominant_reason: Optional[str]
    audible_seconds: float
    total_seconds: float
    opening_masked: bool
    unprovable_policies: list[str]
    review_recommended: bool
    thresholds: AsrThresholds

    @property
    def status(self) -> str:
        return self.classification

    @property
    def turn_assessments(self) -> list[TurnAssessment]:
        return self.turns

    @property
    def masked_turn_indices(self) -> list[int]:
        return [t.index for t in self.turns if not t.audible]

    @property
    def inaudible_turns(self) -> list[int]:
        return self.masked_turn_indices

    @property
    def audible_turn_indices(self) -> list[int]:
        return [t.index for t in self.turns if t.audible]

    @property
    def is_auditable(self) -> bool:
        return self.classification == AUDITABLE

    @property
    def is_partial(self) -> bool:
        return self.classification == PARTIAL

    @property
    def is_unauditable(self) -> bool:
        return self.classification == UNAUDITABLE

    @property
    def needs_review(self) -> bool:
        return self.classification != AUDITABLE or self.review_recommended

    def to_dict(self) -> dict[str, Any]:
        return {
            "coverage": self.coverage,
            "classification": self.classification,
            "status": self.status,
            "dominant_reason": self.dominant_reason,
            "audible_seconds": self.audible_seconds,
            "total_seconds": self.total_seconds,
            "opening_masked": self.opening_masked,
            "unprovable_policies": list(self.unprovable_policies),
            "review_recommended": self.review_recommended,
            "masked_turn_indices": self.masked_turn_indices,
            "turns": [t.to_dict() for t in self.turns],
        }

    def __getitem__(self, key: str) -> Any:
        if key == "status":
            return self.status
        if key == "turn_assessments":
            return self.turn_assessments
        if key == "masked_turn_indices":
            return self.masked_turn_indices
        if key == "inaudible_turns":
            return self.inaudible_turns
        return getattr(self, key)


def compute_coverage(
    turns_or_assessments: Iterable[Any],
    thresholds: AsrThresholds | None = None,
) -> float:
    """Return ``audible_seconds / total_seconds`` for a call."""
    items = list(turns_or_assessments or [])
    total = 0.0
    audible = 0.0
    for item in items:
        if isinstance(item, TurnAssessment):
            duration = item.duration
            is_audible = item.audible
        else:
            duration = _duration(item)
            is_audible = assess_turn(item, thresholds=thresholds).audible
        total += duration
        if is_audible:
            audible += duration
    if total <= 0.0:
        return 0.0
    return min(1.0, max(0.0, audible / total))


def classify_coverage(
    coverage: float,
    thresholds: AsrThresholds | None = None,
) -> str:
    """Map a coverage fraction to AUDITABLE / PARTIAL / UNAUDITABLE."""
    thresholds = thresholds or load_asr_config()
    if coverage >= 1.0 - 1e-9:
        return AUDITABLE
    if coverage >= thresholds.unauditable_below_coverage:
        return PARTIAL
    return UNAUDITABLE


def _dominant_reason(assessments: list[TurnAssessment]) -> Optional[str]:
    duration_by_reason: dict[str, float] = {}
    order: list[str] = []
    for assessment in assessments:
        if assessment.audible:
            continue
        reason = assessment.primary_reason
        if reason is None:
            continue
        if reason not in duration_by_reason:
            duration_by_reason[reason] = 0.0
            order.append(reason)
        duration_by_reason[reason] += assessment.duration
    if not order:
        return None
    return max(order, key=lambda reason: duration_by_reason[reason])


def analyze_call(
    call_or_turns: Any,
    thresholds: AsrThresholds | None = None,
    opening_seconds: float = 30.0,
) -> AsrReport:
    """Assess every turn in a call and classify overall coverage.

    ``call_or_turns`` may be a ``CallRecord``, a dict with a ``turns`` key, or
    a bare list of turn dicts/models.
    """
    thresholds = thresholds or load_asr_config()
    raw_turns = _turns_of(call_or_turns)
    assessments = [assess_turn(turn, index=i, thresholds=thresholds) for i, turn in enumerate(raw_turns)]

    total = sum(a.duration for a in assessments)
    audible = sum(a.duration for a in assessments if a.audible)
    coverage = min(1.0, max(0.0, audible / total)) if total > 0.0 else 0.0
    classification = classify_coverage(coverage, thresholds)

    if not assessments:
        dominant: Optional[str] = NO_CONTENT
    elif classification == UNAUDITABLE:
        dominant = _dominant_reason(assessments) or LOW_CONFIDENCE
    else:
        dominant = None

    opening_agent_turns = [
        a for a in assessments if a.speaker == "agent" and a.start < opening_seconds
    ]
    opening_masked = any(not a.audible for a in opening_agent_turns)
    unprovable = ["agent_identity_disclosure"] if opening_masked else []

    review_recommended = (
        classification == PARTIAL and coverage < thresholds.review_below_coverage
    )

    return AsrReport(
        turns=assessments,
        coverage=round(coverage, 6),
        classification=classification,
        dominant_reason=dominant,
        audible_seconds=round(audible, 6),
        total_seconds=round(total, 6),
        opening_masked=opening_masked,
        unprovable_policies=unprovable,
        review_recommended=review_recommended,
        thresholds=thresholds,
    )


# Convenient aliases used by the pipeline / tests.
assess_call = analyze_call
evaluate_asr = analyze_call
analyze_transcript = analyze_call
AsrSignals = AsrReport
TurnSignals = TurnAssessment


def masked_turns(report: AsrReport) -> list[int]:
    """Indices of turns that are not audible."""
    return report.masked_turn_indices


def opening_window_masked(
    report: AsrReport,
    seconds: float = 30.0,
) -> bool:
    """True when any agent turn in the opening window is inaudible."""
    return any(
        t.speaker == "agent" and t.start < seconds and not t.audible
        for t in report.turns
    )



# ------------------------------------------------------------------ aliases
evaluate_call = analyze_call
check_asr = analyze_call
get_asr_report = analyze_call
load_asr_thresholds = load_asr_config
coverage = compute_coverage
classify = classify_coverage
