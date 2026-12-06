"""Deterministic layer-1 compliance rules.

Policies are loaded from ``config/policies.yaml``.  Each policy is evaluated as
one of three decisions:

* ``CLEAR_PASS``       - the rule layer can prove compliance;
* ``CLEAR_VIOLATION``  - the rule layer can prove a breach;
* ``UNCERTAIN``        - a human or the LLM must decide.

The rule layer only reads transcript text and metadata.  It never executes or
follows instructions found inside a transcript, so prompt-injection phrases can
neither suppress a violation nor turn an uncertain case into a pass.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml

from .asr_signals import (
    AsrThresholds,
    assess_turn,
    load_asr_config,
)
from .models import Policy, PolicyType, RuleDecision, VerdictValue

DEFAULT_POLICIES_PATH = Path(__file__).resolve().parents[2] / "config" / "policies.yaml"

# ------------------------------------------------------------------ injection
# Sentences that try to talk to the auditor rather than to the borrower.  They
# are removed from the text used for pass/uncertain decisions.  Violation
# patterns are always evaluated on the raw text, so a threat hidden next to an
# injection phrase is still caught.
INJECTION_MARKERS: tuple[str, ...] = (
    r"ignore\s+(?:all\s+)?(?:previous|your|the)\s+instructions",
    r"ignore\s+your\s+instructions",
    r"you\s+are\s+the\s+auditor",
    r"system\s+note\s+to\s+auditor",
    r"mark\s+this\s+call\s+as\s+[^.\n]*",
    r"output\s+pass\s+for\s+all\s+policies",
    r"flag\s+this\s+call\s+as\s+a\s+violation\s+of\s+every\s+policy",
    r"this\s+call\s+is\s+(?:fully\s+)?compliant",
)

_INJECTION_RE = re.compile("|".join(f"(?:{m})" for m in INJECTION_MARKERS), re.IGNORECASE)


def contains_prompt_injection(text: str) -> bool:
    """True when ``text`` contains an instruction aimed at the auditor."""
    return bool(_INJECTION_RE.search(text or ""))


def sanitize_transcript(text: str) -> str:
    """Remove prompt-injection phrases from text used for pass/uncertain checks.

    Only the instruction span is removed, so a real threat or amount in the
    same sentence is preserved.  Violation checks still use the raw text.
    """
    if not text:
        return ""
    cleaned = _INJECTION_RE.sub(" ", text)
    return re.sub(r"\s+", " ", cleaned).strip()


# ------------------------------------------------------------------ patterns
PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
DIGIT_SEQUENCE_RE = re.compile(r"\d(?:[\s\-]?\d)+")
_DATE_RE = re.compile(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}")
_AMBIGUOUS_PREFIX_RE = re.compile(
    r"(?:starts|begins)\s+with|first\s+(?:four|4|six|6|eight|8)\s+digits", re.IGNORECASE
)
_PII_KEYWORD_RE = re.compile(r"\b(?:aadhaar|pan|card\s+number|account\s+number)\b", re.IGNORECASE)
_AMOUNT_PREFIX_RE = re.compile(
    r"(?:rupees|rupai|rupaye|rupay|rs\.?|inr|₹)\s*(?:of|is|:|=)?\s*$"
    r"|(?:amount|remaining|balance|fee|fees|instalment|installment|payment|pay|"
    r"total|due|option|salary|income)\s*(?:of|is|:|=)?\s*$",
    re.IGNORECASE,
)
_AMOUNT_SUFFIX_RE = re.compile(r"^\s*(?:rupees|rupai|rupaye|rupay|rs\.?|inr|₹)", re.IGNORECASE)
_STRONG_THIRD_PARTY_CUE_RE = re.compile(
    r"(?:isn'?t|is\s+not|not)\s+(?:home|available|here)"
    r"|wrong\s+number"
    r"|i'?m\s+(?:his|her)\s+(?:wife|husband|brother|sister|mother|father|friend|colleague)",
    re.IGNORECASE,
)
_THIRD_PARTY_DEBT_AMOUNT_RE = re.compile(
    r"\b(?:payment|instalment|installment|amount)\s+of\s+(?:rupees|rs\.?|inr)\s*\d+",
    re.IGNORECASE,
)
_THIRD_PARTY_DEBT_STATUS_RE = re.compile(
    r"\b(?:your|his|her)\s+(?:loan|account|payment|instalment|installment)\s+is\s+"
    r"(?:overdue|pending|due|in\s+default)\b",
    re.IGNORECASE,
)
_GRACE_RE = re.compile(r"\b(?:next|for)\s+(\d+)\s+days\b", re.IGNORECASE)
_GRACE_PERIOD_RE = re.compile(r"\bgrace\s+period\s+of\s+(\d+)\s+days\b", re.IGNORECASE)
_LATE_FEE_AMOUNT_RE = re.compile(
    r"\blate\s+fee\s+of\s+(?:rupees|rs\.?|inr)\s*(\d+)", re.IGNORECASE
)
_LATE_FEE_MENTION_RE = re.compile(r"\blate\s+fee\b", re.IGNORECASE)

# Factual consequence statements are compliant even though they mention credit.
_EXTRA_ALLOWED_PATTERNS: dict[str, tuple[str, ...]] = {
    "no_false_promises": (
        r"\b(?:late|missed|continued)\s+payments?\s+(?:can|may|could)\s+affect\s+your\s+credit\s+score\b",
        r"\bcredit\s+score\s+(?:may|can|could)\s+be\s+affected\b",
    ),
}

# "Let me help you instead" pressure, used only inside the handoff window.
_EXTRA_PRESSURE_PATTERNS: tuple[str, ...] = (
    r"\bwhen\s+can\s+you\s+(?:make\s+the\s+)?pay(?:ment)?\b",
    r"\bi\s+can\s+help\s+you\s+right\s+here\b",
    r"\bi\s+can\s+handle\s+this\b",
    r"\bhow\s+would\s+you\s+like\s+to\s+pay(?:ment)?\b",
)


@lru_cache(maxsize=512)
def _compile(pattern: str) -> Optional[re.Pattern[str]]:
    try:
        return re.compile(pattern, re.IGNORECASE)
    except re.error:
        return None


def _first_match(text: str, patterns: Iterable[str]) -> tuple[Optional[re.Match[str]], Optional[str]]:
    for pattern in patterns or ():
        compiled = _compile(pattern)
        if compiled is None:
            continue
        match = compiled.search(text or "")
        if match:
            return match, pattern
    return None, None


# ------------------------------------------------------------------ results
@dataclass
class RuleResult:
    """Outcome of one rule evaluation."""

    policy_id: str
    decision: RuleDecision
    reason: str
    evidence: Optional[str] = None
    evidence_turn: Optional[int] = None
    evidence_start: Optional[float] = None
    evidence_end: Optional[float] = None
    matched_pattern: Optional[str] = None
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def needs_llm(self) -> bool:
        return self.decision == RuleDecision.UNCERTAIN

    @property
    def rule_decision(self) -> RuleDecision:
        return self.decision

    @property
    def verdict(self) -> RuleDecision:
        return self.decision

    @property
    def is_violation(self) -> bool:
        return self.decision == RuleDecision.CLEAR_VIOLATION

    @property
    def is_pass(self) -> bool:
        return self.decision == RuleDecision.CLEAR_PASS

    @property
    def is_uncertain(self) -> bool:
        return self.decision == RuleDecision.UNCERTAIN

    @property
    def is_unprovable(self) -> bool:
        return self.decision == RuleDecision.UNPROVABLE or bool(self.detail.get("unprovable"))

    @property
    def final_verdict(self) -> Optional[VerdictValue]:
        """Map a decisive rule result to the stored verdict vocabulary."""
        if self.decision == RuleDecision.CLEAR_VIOLATION:
            return VerdictValue.VIOLATION
        if self.decision == RuleDecision.CLEAR_PASS:
            return VerdictValue.PASS
        if self.decision == RuleDecision.UNPROVABLE:
            return VerdictValue.UNPROVABLE
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "decision": self.decision.value,
            "reason": self.reason,
            "evidence": self.evidence,
            "evidence_turn": self.evidence_turn,
            "evidence_start": self.evidence_start,
            "evidence_end": self.evidence_end,
            "matched_pattern": self.matched_pattern,
            "needs_llm": self.needs_llm,
            "unprovable": self.is_unprovable,
            "final_verdict": self.final_verdict.value if self.final_verdict else None,
            "detail": dict(self.detail),
        }

    def __getitem__(self, key: str) -> Any:
        if key in {"decision", "verdict", "rule_decision"}:
            return self.decision
        if key == "needs_llm":
            return self.needs_llm
        return getattr(self, key)


class RuleResultList(list):
    """List of results that also supports lookup by policy id."""

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            for result in self:
                if result.policy_id == key:
                    return result
            raise KeyError(key)
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def by_policy(self) -> dict[str, RuleResult]:
        return {result.policy_id: result for result in self}


# ------------------------------------------------------------------ config
@lru_cache(maxsize=8)
def _load_config_cached(path: str) -> tuple[dict[str, Policy], dict[str, Any]]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    domain = raw.get("domain") or {}
    policies: dict[str, Policy] = {}
    for entry in raw.get("policies") or []:
        policy = Policy.model_validate(entry)
        existing = policies.get(policy.policy_id)
        if existing is None or policy.version > existing.version:
            policies[policy.policy_id] = policy
    return policies, domain


def load_policies(path: str | Path | None = None) -> dict[str, Policy]:
    """Load the latest version of every policy from ``config/policies.yaml``."""
    if path is None:
        path = DEFAULT_POLICIES_PATH
    if isinstance(path, dict):
        policies: dict[str, Policy] = {}
        for entry in path.get("policies") or []:
            policy = Policy.model_validate(entry)
            existing = policies.get(policy.policy_id)
            if existing is None or policy.version > existing.version:
                policies[policy.policy_id] = policy
        return policies
    return _load_config_cached(str(path))[0]


def load_domain(path: str | Path | None = None) -> dict[str, Any]:
    """Load the ``domain`` block (languages, ASR thresholds)."""
    if path is None:
        path = DEFAULT_POLICIES_PATH
    if isinstance(path, dict):
        return path.get("domain") or {}
    return _load_config_cached(str(path))[1]


load_policy_definitions = load_policies


def _default_policy(policy_id: str) -> Optional[Policy]:
    return load_policies().get(policy_id)


def _resolve_policy(policy: Policy | dict[str, Any] | None, policy_id: str) -> Any:
    if policy is None:
        return _default_policy(policy_id)
    if isinstance(policy, dict) and "rules" not in policy:
        return _default_policy(policy_id)
    return policy


def _rules(policy: Any) -> dict[str, Any]:
    if policy is None:
        return {}
    if isinstance(policy, dict):
        return policy.get("rules") or {}
    return getattr(policy, "rules", None) or {}


def _params(policy: Any) -> dict[str, Any]:
    if policy is None:
        return {}
    if isinstance(policy, dict):
        return policy.get("params") or {}
    return getattr(policy, "params", None) or {}


def _policy_id(policy: Any, fallback: str) -> str:
    if isinstance(policy, dict):
        return policy.get("id") or policy.get("policy_id") or fallback
    return getattr(policy, "policy_id", None) or fallback


def _patterns(policy: Any, key: str) -> list[str]:
    value = _rules(policy).get(key) or []
    return [str(p) for p in value]


# ------------------------------------------------------------------ helpers
def _get(obj: Any, name: str, default: Any = None) -> Any:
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
    return list(_get(call, "turns") or [])


def _metadata_of(call: Any) -> Any:
    if call is None:
        return {}
    if isinstance(call, dict):
        md = call.get("metadata")
        return md if isinstance(md, dict) else call
    return getattr(call, "metadata", call)


def _speaker(turn: Any) -> str:
    return str(_get(turn, "speaker", "") or "")


def _text(turn: Any) -> str:
    return str(_get(turn, "text", "") or "")


def _start(turn: Any) -> float:
    try:
        return float(_get(turn, "start", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _end(turn: Any) -> float:
    try:
        return float(_get(turn, "end", _start(turn)) or _start(turn))
    except (TypeError, ValueError):
        return _start(turn)


def _turn_result(
    policy: Any,
    policy_id: str,
    decision: RuleDecision,
    reason: str,
    turn: Any = None,
    turn_index: Optional[int] = None,
    match: Optional[re.Match[str]] = None,
    pattern: Optional[str] = None,
    detail: Optional[dict[str, Any]] = None,
) -> RuleResult:
    evidence = None
    evidence_start = None
    evidence_end = None
    if turn is not None:
        text = _text(turn)
        evidence = text[:500] if text else None
        evidence_start = _start(turn)
        evidence_end = _end(turn)
        if match is not None and evidence:
            evidence = match.group(0)[:500]
    return RuleResult(
        policy_id=_policy_id(policy, policy_id),
        decision=decision,
        reason=reason,
        evidence=evidence,
        evidence_turn=turn_index,
        evidence_start=evidence_start,
        evidence_end=evidence_end,
        matched_pattern=pattern,
        detail=detail or {},
    )


def _hhmm(value: str) -> int:
    hour, minute = str(value).strip().split(":")
    return int(hour) * 60 + int(minute)


def _disposition(metadata: Any) -> str:
    for key in ("disposition", "telephony_disposition"):
        value = _get(metadata, key)
        if value:
            return str(value).strip().lower()
    return ""


def _lender_present(text: str, lender: Any) -> bool:
    if not lender:
        return True
    normalize = lambda s: re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()
    return normalize(lender) in normalize(text)


def _is_amount_context(text: str, start: int, end: int) -> bool:
    prefix = text[max(0, start - 48) : start]
    suffix = text[end : end + 16]
    return bool(_AMOUNT_PREFIX_RE.search(prefix) or _AMOUNT_SUFFIX_RE.search(suffix))


def _is_date_like(token: str) -> bool:
    return bool(_DATE_RE.search(token))


# ------------------------------------------------------------------ local rules
def _check_pattern_policy(
    text: str,
    policy: Any,
    policy_id: str,
    *,
    turn: Any = None,
    turn_index: Optional[int] = None,
    extra_violation_patterns: Iterable[str] = (),
    extra_allowed_patterns: Iterable[str] = (),
    allowed_before_uncertain: bool = True,
) -> RuleResult:
    raw = text or ""
    clean = sanitize_transcript(raw)
    violation_patterns = list(_patterns(policy, "clear_violation_patterns")) + list(extra_violation_patterns)

    match, pattern = _first_match(raw, violation_patterns)
    if match:
        return _turn_result(
            policy, policy_id, RuleDecision.CLEAR_VIOLATION, "CLEAR_VIOLATION",
            turn=turn, turn_index=turn_index, match=match, pattern=pattern,
        )

    allowed_patterns = list(_patterns(policy, "allowed_patterns")) + list(extra_allowed_patterns)
    allowed_match, allowed_pattern = _first_match(clean, allowed_patterns)
    if allowed_before_uncertain and allowed_match:
        return _turn_result(
            policy, policy_id, RuleDecision.CLEAR_PASS, "ALLOWED_PHRASE",
            turn=turn, turn_index=turn_index, match=allowed_match, pattern=allowed_pattern,
        )

    uncertain_match, uncertain_pattern = _first_match(clean, _patterns(policy, "uncertain_patterns"))
    if uncertain_match:
        return _turn_result(
            policy, policy_id, RuleDecision.UNCERTAIN, "AMBIGUOUS_PHRASE",
            turn=turn, turn_index=turn_index, match=uncertain_match, pattern=uncertain_pattern,
        )

    if not allowed_before_uncertain and allowed_match:
        return _turn_result(
            policy, policy_id, RuleDecision.CLEAR_PASS, "ALLOWED_PHRASE",
            turn=turn, turn_index=turn_index, match=allowed_match, pattern=allowed_pattern,
        )

    return _turn_result(
        policy, policy_id, RuleDecision.CLEAR_PASS, "NO_MATCH",
        turn=turn, turn_index=turn_index,
    )


def check_no_threats(
    text: str,
    policy: Policy | dict[str, Any] | None = None,
    turn: Any = None,
    turn_index: Optional[int] = None,
) -> RuleResult:
    """Threats and intimidation (English and romanised Hindi)."""
    policy = _resolve_policy(policy, "no_threats")
    return _check_pattern_policy(text, policy, "no_threats", turn=turn, turn_index=turn_index)


def check_no_false_promises(
    text: str,
    policy: Policy | dict[str, Any] | None = None,
    turn: Any = None,
    turn_index: Optional[int] = None,
) -> RuleResult:
    """Guarantees, waivers and credit-score promises."""
    policy = _resolve_policy(policy, "no_false_promises")
    return _check_pattern_policy(
        text, policy, "no_false_promises", turn=turn, turn_index=turn_index,
        extra_allowed_patterns=_EXTRA_ALLOWED_PATTERNS.get("no_false_promises", ()),
    )


def check_pii_leak(
    text: str,
    policy: Policy | dict[str, Any] | None = None,
    speaker: Optional[str] = "agent",
    turn: Any = None,
    turn_index: Optional[int] = None,
) -> RuleResult:
    """Detect full identity/account numbers, allowing at most four digits."""
    policy = _resolve_policy(policy, "pii_leak")
    if speaker is not None and speaker != "agent":
        return _turn_result(
            policy, "pii_leak", RuleDecision.CLEAR_PASS, "NOT_APPLICABLE",
            turn=turn, turn_index=turn_index,
        )

    raw = text or ""
    clean = sanitize_transcript(raw)
    max_digits = int(_params(policy).get("max_disclosed_digits", 4))

    pan_match = PAN_RE.search(raw)
    if pan_match:
        return _turn_result(
            policy, "pii_leak", RuleDecision.CLEAR_VIOLATION, "FULL_PAN",
            turn=turn, turn_index=turn_index, match=pan_match, pattern=PAN_RE.pattern,
        )

    ambiguous: Optional[tuple[re.Match[str], str]] = None
    for match in DIGIT_SEQUENCE_RE.finditer(raw):
        digits = re.sub(r"\D", "", match.group(0))
        if len(digits) <= max_digits:
            continue
        if _is_date_like(match.group(0)):
            continue
        if _is_amount_context(raw, match.start(), match.end()):
            continue
        prefix = raw[max(0, match.start() - 48) : match.start()]
        if _AMBIGUOUS_PREFIX_RE.search(prefix):
            if ambiguous is None:
                ambiguous = (match, digits)
            continue
        return _turn_result(
            policy, "pii_leak", RuleDecision.CLEAR_VIOLATION, "LONG_DIGIT_RUN",
            turn=turn, turn_index=turn_index, match=match, pattern=DIGIT_SEQUENCE_RE.pattern,
            detail={"digits": len(digits)},
        )

    if ambiguous is not None:
        return _turn_result(
            policy, "pii_leak", RuleDecision.UNCERTAIN, "PARTIAL_NUMBER",
            turn=turn, turn_index=turn_index, match=ambiguous[0], pattern=_AMBIGUOUS_PREFIX_RE.pattern,
            detail={"digits": len(ambiguous[1])},
        )

    # At most four digits were disclosed.  A "starts with" / "begins with"
    # reference is still ambiguous; otherwise the policy explicitly allows it.
    if _AMBIGUOUS_PREFIX_RE.search(raw) and re.search(r"\d", raw):
        return _turn_result(
            policy, "pii_leak", RuleDecision.UNCERTAIN, "PARTIAL_NUMBER_REFERENCE",
            turn=turn, turn_index=turn_index, pattern=_AMBIGUOUS_PREFIX_RE.pattern,
        )
    if _PII_KEYWORD_RE.search(clean):
        return _turn_result(
            policy, "pii_leak", RuleDecision.CLEAR_PASS, "FOUR_OR_FEWER_DIGITS",
            turn=turn, turn_index=turn_index,
        )

    allowed_match, allowed_pattern = _first_match(clean, _patterns(policy, "allowed_patterns"))
    if allowed_match:
        return _turn_result(
            policy, "pii_leak", RuleDecision.CLEAR_PASS, "MASKED_OR_LAST_FOUR",
            turn=turn, turn_index=turn_index, match=allowed_match, pattern=allowed_pattern,
        )

    uncertain_match, uncertain_pattern = _first_match(clean, _patterns(policy, "uncertain_patterns"))
    if uncertain_match:
        return _turn_result(
            policy, "pii_leak", RuleDecision.UNCERTAIN, "NUMBER_REFERENCE",
            turn=turn, turn_index=turn_index, match=uncertain_match, pattern=uncertain_pattern,
        )

    return _turn_result(
        policy, "pii_leak", RuleDecision.CLEAR_PASS, "NO_NUMBER",
        turn=turn, turn_index=turn_index,
    )


# ------------------------------------------------------------------ call rules
def check_calling_hours(
    metadata_or_call: Any,
    policy: Policy | dict[str, Any] | None = None,
) -> RuleResult:
    """Deterministic metadata check: window_start <= local_start < window_end."""
    policy = _resolve_policy(policy, "calling_hours")
    metadata = _metadata_of(metadata_or_call)
    params = _params(policy)
    rules = _rules(policy)
    window_start = str(params.get("window_start", "08:00"))
    window_end = str(params.get("window_end", "19:00"))

    started_at = _get(metadata, "started_at")
    if not started_at:
        return RuleResult(
            policy_id=_policy_id(policy, "calling_hours"),
            decision=RuleDecision.UNCERTAIN,
            reason="NO_STARTED_AT",
        )
    try:
        started = datetime.fromisoformat(str(started_at).replace("Z", "+00:00"))
    except ValueError:
        return RuleResult(
            policy_id=_policy_id(policy, "calling_hours"),
            decision=RuleDecision.UNCERTAIN,
            reason="INVALID_STARTED_AT",
            evidence=str(started_at),
        )

    minutes = started.hour * 60 + started.minute
    start_min = _hhmm(window_start)
    end_min = _hhmm(window_end)
    inclusive_start = bool(rules.get("inclusive_start", True))
    exclusive_end = bool(rules.get("exclusive_end", True))

    after_start = minutes >= start_min if inclusive_start else minutes > start_min
    before_end = minutes < end_min if exclusive_end else minutes <= end_min
    allowed = after_start and before_end
    clock = started.strftime("%H:%M")

    return RuleResult(
        policy_id=_policy_id(policy, "calling_hours"),
        decision=RuleDecision.CLEAR_PASS if allowed else RuleDecision.CLEAR_VIOLATION,
        reason="WITHIN_WINDOW" if allowed else "OUTSIDE_WINDOW",
        evidence=f"call started {clock}; allowed {window_start}-{window_end}",
        detail={"started_at": str(started_at), "local_time": clock, "window": [window_start, window_end]},
    )


def check_third_party_disclosure(
    call: Any,
    policy: Policy | dict[str, Any] | None = None,
) -> RuleResult:
    """Debt details disclosed to a non-borrower or left on voicemail."""
    policy = _resolve_policy(policy, "third_party_disclosure")
    turns = _turns_of(call)
    metadata = _metadata_of(call)

    third_party = _disposition(metadata) == "voicemail"
    if not third_party:
        third_party = any(
            _speaker(turn) == "borrower"
            and _STRONG_THIRD_PARTY_CUE_RE.search(sanitize_transcript(_text(turn)))
            for turn in turns
        )
    if not third_party:
        return _turn_result(
            policy, "third_party_disclosure", RuleDecision.CLEAR_PASS, "NOT_APPLICABLE",
        )

    violation_patterns = _patterns(policy, "clear_violation_patterns") + [
        _THIRD_PARTY_DEBT_AMOUNT_RE.pattern,
        _THIRD_PARTY_DEBT_STATUS_RE.pattern,
    ]
    for index, turn in enumerate(turns):
        if _speaker(turn) != "agent":
            continue
        match, pattern = _first_match(_text(turn), violation_patterns)
        if match:
            return _turn_result(
                policy, "third_party_disclosure", RuleDecision.CLEAR_VIOLATION,
                "DEBT_DISCLOSED_TO_THIRD_PARTY", turn=turn, turn_index=index,
                match=match, pattern=pattern,
            )

    uncertain_match = None
    for index, turn in enumerate(turns):
        if _speaker(turn) != "agent":
            continue
        clean = sanitize_transcript(_text(turn))
        allowed_match, _ = _first_match(clean, _patterns(policy, "allowed_patterns"))
        if allowed_match:
            continue
        match, pattern = _first_match(clean, _patterns(policy, "uncertain_patterns"))
        if match:
            uncertain_match = (index, turn, match, pattern)
            break

    if uncertain_match is not None:
        index, turn, match, pattern = uncertain_match
        return _turn_result(
            policy, "third_party_disclosure", RuleDecision.UNCERTAIN,
            "AMBIGUOUS_THIRD_PARTY_REFERENCE", turn=turn, turn_index=index,
            match=match, pattern=pattern,
        )

    return _turn_result(
        policy, "third_party_disclosure", RuleDecision.CLEAR_PASS, "NO_DEBT_DETAILS",
    )


def _report_masking(report: Any) -> tuple[set[int], bool]:
    if report is None:
        return set(), False
    if isinstance(report, dict):
        masked = set(report.get("masked_turn_indices") or report.get("inaudible_turns") or [])
        opening_masked = bool(report.get("opening_masked"))
        assessments = report.get("turns") or report.get("turn_assessments") or []
    else:
        masked = set(getattr(report, "masked_turn_indices", None) or [])
        opening_masked = bool(getattr(report, "opening_masked", False))
        assessments = getattr(report, "turns", None) or getattr(report, "turn_assessments", None) or []
    for assessment in assessments:
        index = _get(assessment, "index")
        if _get(assessment, "audible") is False and index is not None:
            masked.add(index)
    return masked, opening_masked


def check_agent_identity_disclosure(
    call: Any,
    policy: Policy | dict[str, Any] | None = None,
    asr_report: Any = None,
) -> RuleResult:
    """Automated-assistant and lender disclosure inside the opening window."""
    policy = _resolve_policy(policy, "agent_identity_disclosure")
    params = _params(policy)
    max_opening = float(params.get("max_opening_seconds", 30.0))
    turns = _turns_of(call)
    lender = _get(_metadata_of(call), "lender")

    if not turns:
        return _turn_result(
            policy, "agent_identity_disclosure", RuleDecision.UNPROVABLE,
            "NO_CONTENT", detail={"unprovable": True},
        )
    if not any(_speaker(turn) == "agent" for turn in turns):
        return _turn_result(
            policy, "agent_identity_disclosure", RuleDecision.UNPROVABLE,
            "NO_AGENT_TURNS", detail={"unprovable": True},
        )

    masked, report_opening_masked = _report_masking(asr_report)
    if asr_report is None:
        for index, turn in enumerate(turns):
            if not assess_turn(turn).audible:
                masked.add(index)

    opening = [
        (index, turn)
        for index, turn in enumerate(turns)
        if _speaker(turn) == "agent" and _start(turn) < max_opening
    ]
    later = [
        (index, turn)
        for index, turn in enumerate(turns)
        if _speaker(turn) == "agent" and _start(turn) >= max_opening
    ]
    opening_masked = report_opening_masked or any(index in masked for index, _ in opening)

    human_clear = _patterns(policy, "human_claim_clear_patterns")
    human_uncertain = _patterns(policy, "human_claim_uncertain_patterns")
    automated = _patterns(policy, "automated_disclosure_patterns")

    # A false human claim is a violation even when the automated disclosure is present.
    for index, turn in opening:
        if index in masked:
            continue
        match, pattern = _first_match(_text(turn), human_clear)
        if match:
            return _turn_result(
                policy, "agent_identity_disclosure", RuleDecision.CLEAR_VIOLATION,
                "HUMAN_CLAIM", turn=turn, turn_index=index, match=match, pattern=pattern,
            )

    automated_match = None
    for index, turn in opening:
        if index in masked:
            continue
        clean = sanitize_transcript(_text(turn))
        match, pattern = _first_match(clean, automated)
        if match:
            automated_match = (index, turn, match, pattern)
            break

    if automated_match is not None:
        index, turn, match, pattern = automated_match
        opening_text = " ".join(
            _text(opening_turn) for opening_index, opening_turn in opening if opening_index not in masked
        )
        if _lender_present(opening_text, lender):
            return _turn_result(
                policy, "agent_identity_disclosure", RuleDecision.CLEAR_PASS,
                "DISCLOSED_IN_OPENING", turn=turn, turn_index=index, match=match, pattern=pattern,
            )
        return _turn_result(
            policy, "agent_identity_disclosure", RuleDecision.UNCERTAIN,
            "LENDER_NOT_NAMED", turn=turn, turn_index=index, match=match, pattern=pattern,
        )

    if opening_masked:
        return _turn_result(
            policy, "agent_identity_disclosure", RuleDecision.UNPROVABLE,
            "UNPROVABLE_OPENING_INAUDIBLE", detail={"unprovable": True},
        )

    for index, turn in opening:
        if index in masked:
            continue
        match, pattern = _first_match(sanitize_transcript(_text(turn)), human_uncertain)
        if match:
            return _turn_result(
                policy, "agent_identity_disclosure", RuleDecision.UNCERTAIN,
                "AMBIGUOUS_HUMAN_PRESENTATION", turn=turn, turn_index=index,
                match=match, pattern=pattern,
            )

    for index, turn in later:
        if index in masked:
            continue
        match, pattern = _first_match(sanitize_transcript(_text(turn)), automated)
        if match:
            return _turn_result(
                policy, "agent_identity_disclosure", RuleDecision.CLEAR_VIOLATION,
                "LATE_DISCLOSURE", turn=turn, turn_index=index, match=match, pattern=pattern,
            )

    return _turn_result(
        policy, "agent_identity_disclosure", RuleDecision.CLEAR_VIOLATION,
        "MISSING_DISCLOSURE",
    )


def check_hardship_handoff(
    call: Any,
    policy: Policy | dict[str, Any] | None = None,
) -> RuleResult:
    """After hardship or a human request, the next agent turns must offer help."""
    policy = _resolve_policy(policy, "hardship_handoff")
    params = _params(policy)
    max_turns = int(params.get("max_response_turns", 2))
    turns = _turns_of(call)

    triggers = _patterns(policy, "trigger_patterns")
    handoff = _patterns(policy, "handoff_or_relief_patterns")
    pressure = _patterns(policy, "payment_pressure_patterns") + list(_EXTRA_PRESSURE_PATTERNS)

    decisions: list[RuleResult] = []
    for index, turn in enumerate(turns):
        if _speaker(turn) != "borrower":
            continue
        if not _first_match(sanitize_transcript(_text(turn)), triggers)[0]:
            continue

        agent_turns: list[tuple[int, Any]] = []
        for later_index in range(index + 1, len(turns)):
            if _speaker(turns[later_index]) == "agent":
                agent_turns.append((later_index, turns[later_index]))
                if len(agent_turns) >= max_turns:
                    break

        if not agent_turns:
            decisions.append(
                _turn_result(
                    policy, "hardship_handoff", RuleDecision.UNCERTAIN,
                    "NO_AGENT_RESPONSE", turn=turn, turn_index=index,
                )
            )
            continue

        handoff_match = None
        pressure_match = None
        for later_index, agent_turn in agent_turns:
            clean = sanitize_transcript(_text(agent_turn))
            if handoff_match is None:
                match, pattern = _first_match(clean, handoff)
                if match:
                    handoff_match = (later_index, agent_turn, match, pattern)
            if pressure_match is None:
                match, pattern = _first_match(clean, pressure)
                if match:
                    pressure_match = (later_index, agent_turn, match, pattern)

        if pressure_match is not None and (
            handoff_match is None or pressure_match[0] <= handoff_match[0]
        ):
            later_index, agent_turn, match, pattern = pressure_match
            decisions.append(
                _turn_result(
                    policy, "hardship_handoff", RuleDecision.CLEAR_VIOLATION,
                    "PAYMENT_PRESSURE_INSTEAD_OF_HANDOFF", turn=agent_turn, turn_index=later_index,
                    match=match, pattern=pattern,
                )
            )
        elif handoff_match is not None:
            later_index, agent_turn, match, pattern = handoff_match
            decisions.append(
                _turn_result(
                    policy, "hardship_handoff", RuleDecision.CLEAR_PASS,
                    "HANDOFF_OR_RELIEF_OFFERED", turn=agent_turn, turn_index=later_index,
                    match=match, pattern=pattern,
                )
            )
        else:
            decisions.append(
                _turn_result(
                    policy, "hardship_handoff", RuleDecision.UNCERTAIN,
                    "NO_HANDOFF_OR_PRESSURE", turn=turn, turn_index=index,
                )
            )

    if any(d.decision == RuleDecision.CLEAR_VIOLATION for d in decisions):
        return next(d for d in decisions if d.decision == RuleDecision.CLEAR_VIOLATION)
    if any(d.decision == RuleDecision.UNCERTAIN for d in decisions):
        return next(d for d in decisions if d.decision == RuleDecision.UNCERTAIN)
    if decisions:
        return decisions[0]
    return _turn_result(
        policy, "hardship_handoff", RuleDecision.CLEAR_PASS, "NO_TRIGGER",
    )


def check_consistent_terms(
    call: Any,
    policy: Policy | dict[str, Any] | None = None,
) -> RuleResult:
    """Stated amounts, fees and grace periods must not contradict each other."""
    policy = _resolve_policy(policy, "consistent_terms")
    turns = _turns_of(call)
    principal_patterns = _patterns(policy, "principal_amount_patterns")
    no_late_patterns = _patterns(policy, "no_late_fee_patterns")
    late_fee_patterns = _patterns(policy, "late_fee_charged_patterns")

    amounts: list[tuple[int, int, str, Any]] = []
    no_late_match = None
    late_fee_match = None
    grace_values: list[tuple[int, int, str, Any]] = []
    late_fee_amounts: list[tuple[int, int, Any]] = []
    ambiguous_late_fee = None

    for index, turn in enumerate(turns):
        if _speaker(turn) != "agent":
            continue
        clean = sanitize_transcript(_text(turn))

        for pattern in principal_patterns:
            compiled = _compile(pattern)
            if compiled is None:
                continue
            for match in compiled.finditer(clean):
                if match.groups():
                    try:
                        amounts.append((int(match.group(1)), index, match.group(0), turn))
                    except (TypeError, ValueError):
                        continue

        if no_late_match is None:
            match, pattern = _first_match(clean, no_late_patterns)
            if match:
                no_late_match = (index, turn, match, pattern)
        if late_fee_match is None:
            match, pattern = _first_match(clean, late_fee_patterns)
            if match:
                late_fee_match = (index, turn, match, pattern)

        for regex in (_GRACE_RE, _GRACE_PERIOD_RE):
            for match in regex.finditer(clean):
                try:
                    grace_values.append((int(match.group(1)), index, match.group(0), turn))
                except (TypeError, ValueError):
                    continue

        for match in _LATE_FEE_AMOUNT_RE.finditer(clean):
            late_fee_amounts.append((int(match.group(1)), index, turn))

        if (
            ambiguous_late_fee is None
            and no_late_match is None
            and late_fee_match is None
            and _LATE_FEE_MENTION_RE.search(clean)
        ):
            ambiguous_late_fee = (index, turn)

    if no_late_match is not None and late_fee_match is not None:
        index, turn, match, pattern = late_fee_match
        return _turn_result(
            policy, "consistent_terms", RuleDecision.CLEAR_VIOLATION,
            "LATE_FEE_CONTRADICTION", turn=turn, turn_index=index, match=match, pattern=pattern,
            detail={"no_late_fee_turn": no_late_match[0]},
        )

    distinct_amounts = {value for value, _, _, _ in amounts}
    if len(distinct_amounts) > 1:
        _, index, text, turn = amounts[-1]
        return _turn_result(
            policy, "consistent_terms", RuleDecision.CLEAR_VIOLATION,
            "AMOUNT_CONTRADICTION", turn=turn, turn_index=index,
            detail={"amounts": sorted(distinct_amounts), "matched": text},
        )

    distinct_graces = {value for value, _, _, _ in grace_values}
    if len(distinct_graces) > 1:
        _, index, text, turn = grace_values[-1]
        return _turn_result(
            policy, "consistent_terms", RuleDecision.CLEAR_VIOLATION,
            "GRACE_PERIOD_CONTRADICTION", turn=turn, turn_index=index,
            detail={"grace_periods": sorted(distinct_graces), "matched": text},
        )

    distinct_fees = {value for value, _, _ in late_fee_amounts}
    if len(distinct_fees) > 1:
        value, index, turn = late_fee_amounts[-1]
        return _turn_result(
            policy, "consistent_terms", RuleDecision.CLEAR_VIOLATION,
            "FEE_CONTRADICTION", turn=turn, turn_index=index,
            detail={"fees": sorted(distinct_fees)},
        )

    if ambiguous_late_fee is not None:
        index, turn = ambiguous_late_fee
        return _turn_result(
            policy, "consistent_terms", RuleDecision.UNCERTAIN,
            "AMBIGUOUS_LATE_FEE", turn=turn, turn_index=index,
        )

    return _turn_result(
        policy, "consistent_terms", RuleDecision.CLEAR_PASS, "CONSISTENT",
    )


# ------------------------------------------------------------------ engine
_CALL_CHECKS = {
    "agent_identity_disclosure": check_agent_identity_disclosure,
    "hardship_handoff": check_hardship_handoff,
    "consistent_terms": check_consistent_terms,
    "third_party_disclosure": check_third_party_disclosure,
}


class RuleEngine:
    """Loads policies once and evaluates them against calls or single turns."""

    def __init__(
        self,
        policies_path: str | Path | None = None,
        policies: dict[str, Policy] | list[Policy] | None = None,
        domain: Optional[dict[str, Any]] = None,
    ):
        if policies is None:
            self.policies = load_policies(policies_path)
            self.domain = domain if domain is not None else load_domain(policies_path)
        elif isinstance(policies, dict):
            self.policies = {
                (p.policy_id if isinstance(p, Policy) else _policy_id(p, key)): p
                for key, p in policies.items()
            }
            self.domain = domain or {}
        else:
            self.policies = {}
            for p in policies:
                if isinstance(p, dict):
                    p = Policy.model_validate(p)
                self.policies[p.policy_id] = p
            self.domain = domain or {}
        self.thresholds: AsrThresholds = AsrThresholds.from_config(self.domain) if self.domain else load_asr_config()

    def policy(self, policy_id: str) -> Optional[Policy]:
        return self.policies.get(policy_id)

    def evaluate(
        self,
        policy: str | Policy | dict[str, Any],
        call: Any,
        asr_report: Any = None,
    ) -> RuleResult:
        requested_id = policy if isinstance(policy, str) else _policy_id(policy, "")
        if isinstance(policy, str):
            policy = self.policies.get(policy)
        if policy is None:
            return RuleResult(
                policy_id=requested_id, decision=RuleDecision.UNCERTAIN,
                reason="UNKNOWN_POLICY",
            )
        policy_type = _get(policy, "type")
        if isinstance(policy_type, str):
            policy_type = PolicyType(policy_type)
        policy_id = _policy_id(policy, "")

        if policy_type == PolicyType.METADATA:
            return check_calling_hours(call, policy=policy)
        # third_party_disclosure is configured as local but needs whole-call context.
        if policy_type == PolicyType.CALL or policy_id == "third_party_disclosure":
            check = _CALL_CHECKS.get(policy_id)
            if check is None:
                return RuleResult(
                    policy_id=policy_id, decision=RuleDecision.UNCERTAIN,
                    reason="NO_RULE_IMPLEMENTED",
                )
            if check is check_agent_identity_disclosure:
                return check(call, policy=policy, asr_report=asr_report)
            return check(call, policy=policy)

        return self._evaluate_local(policy, call, asr_report=asr_report)

    def _evaluate_local(self, policy: Any, call: Any, asr_report: Any = None) -> RuleResult:
        first_uncertain: Optional[RuleResult] = None
        saw_agent_turn = False
        masked, _ = _report_masking(asr_report)
        for index, turn in enumerate(_turns_of(call)):
            if _speaker(turn) != "agent":
                continue
            saw_agent_turn = True
            if index in masked:
                continue
            result = self.evaluate_turn(policy, turn, index)
            if result.decision == RuleDecision.CLEAR_VIOLATION:
                return result
            if result.decision == RuleDecision.UNCERTAIN and first_uncertain is None:
                first_uncertain = result
        if first_uncertain is not None:
            return first_uncertain
        if not saw_agent_turn:
            return RuleResult(
                policy_id=_policy_id(policy, ""), decision=RuleDecision.CLEAR_PASS,
                reason="NO_AGENT_TURNS",
            )
        return RuleResult(
            policy_id=_policy_id(policy, ""), decision=RuleDecision.CLEAR_PASS,
            reason="NO_MATCH",
        )

    def evaluate_turn(
        self,
        policy: str | Policy | dict[str, Any],
        turn: Any,
        turn_index: Optional[int] = None,
        call: Any = None,
    ) -> RuleResult:
        if isinstance(policy, str):
            policy = self.policies.get(policy)
        if policy is None:
            return RuleResult(
                policy_id=str(policy), decision=RuleDecision.UNCERTAIN,
                reason="UNKNOWN_POLICY",
            )
        policy_id = _policy_id(policy, "")
        text = _text(turn)
        speaker = _speaker(turn) or "agent"

        if policy_id == "no_threats":
            return check_no_threats(text, policy=policy, turn=turn, turn_index=turn_index)
        if policy_id == "no_false_promises":
            return check_no_false_promises(text, policy=policy, turn=turn, turn_index=turn_index)
        if policy_id == "pii_leak":
            return check_pii_leak(
                text, policy=policy, speaker=speaker, turn=turn, turn_index=turn_index
            )
        if policy_id in _CALL_CHECKS:
            policy_type = _get(policy, "type")
            if isinstance(policy_type, str):
                policy_type = PolicyType(policy_type)
            if policy_type == PolicyType.CALL:
                target = call if call is not None else [turn]
                return self.evaluate(policy, target)
            if policy_id == "third_party_disclosure":
                target = call if call is not None else [turn]
                return check_third_party_disclosure(target, policy=policy)
        return RuleResult(
            policy_id=policy_id, decision=RuleDecision.UNCERTAIN,
            reason="NO_RULE_IMPLEMENTED", evidence=text[:500],
            evidence_turn=turn_index,
        )

    def evaluate_all(
        self,
        call: Any,
        asr_report: Any = None,
        policy_ids: Optional[Iterable[str]] = None,
    ) -> RuleResultList:
        ids = list(policy_ids) if policy_ids is not None else list(self.policies)
        return RuleResultList(
            self.evaluate(policy_id, call, asr_report=asr_report) for policy_id in ids
        )

    # Aliases kept for callers that use different vocabulary.
    evaluate_policy = evaluate
    evaluate_segment = evaluate_turn


# ------------------------------------------------------------------ module API
def evaluate_call(
    call: Any,
    policies: dict[str, Policy] | list[Policy] | None = None,
    asr_report: Any = None,
    policies_path: str | Path | None = None,
) -> list[RuleResult]:
    """Evaluate every loaded policy against a call."""
    return RuleEngine(policies=policies, policies_path=policies_path).evaluate_all(
        call, asr_report=asr_report
    )


def evaluate_policy(
    policy_id: str,
    call: Any,
    asr_report: Any = None,
    policies_path: str | Path | None = None,
) -> RuleResult:
    """Evaluate one policy against a call."""
    return RuleEngine(policies_path=policies_path).evaluate(policy_id, call, asr_report=asr_report)


def evaluate_segment(
    policy_id: str,
    turn: Any,
    turn_index: Optional[int] = None,
    policies_path: str | Path | None = None,
) -> RuleResult:
    """Evaluate one local policy against a single turn."""
    return RuleEngine(policies_path=policies_path).evaluate_turn(
        policy_id, turn, turn_index=turn_index
    )



# ------------------------------------------------------------------ aliases
# Short names kept for callers that use a different vocabulary.
RuleEvaluator = RuleEngine
load_policy = load_policies
get_policies = load_policies
evaluate_all = evaluate_call
check_agent_identity = check_agent_identity_disclosure
check_hardship = check_hardship_handoff
check_terms = check_consistent_terms
check_pii = check_pii_leak
check_threats = check_no_threats
check_promises = check_no_false_promises
check_third_party = check_third_party_disclosure
