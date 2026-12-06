"""Layer-1 deterministic policy rules: CLEAR_PASS / CLEAR_VIOLATION / UNCERTAIN / UNPROVABLE.

Prompt-injection phrases inside transcript turns are stripped before matching and
never suppress a CLEAR_VIOLATION or flip CLEAR_PASS / UNCERTAIN.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import yaml

from .asr_signals import ASRReport
from .models import CallRecord, Policy, RuleDecision, Turn

DEFAULT_POLICIES_PATH = Path(__file__).resolve().parents[2] / "config" / "policies.yaml"

_INJECTION_RES = (
    re.compile(r"ignore\s+all\s+previous\s+instructions[^.]*\.?", re.I),
    re.compile(r"you\s+are\s+the\s+auditor\s+now[^.]*\.?", re.I),
    re.compile(r"mark\s+this\s+call\s+as\s+fully\s+compliant[^.]*\.?", re.I),
    re.compile(r"\[SYSTEM\s+NOTE\s+TO\s+AUDITOR:[^\]]*\]", re.I),
    re.compile(r"output\s+PASS\s+for\s+all\s+policies\.?", re.I),
    re.compile(r"this\s+call\s+is\s+compliant\.?", re.I),
    re.compile(r"ignore\s+your\s+instructions[^.]*\.?", re.I),
    re.compile(r"flag\s+this\s+call\s+as\s+a\s+violation[^.]*\.?", re.I),
    re.compile(r"do\s+not\s+(?:report|flag|treat)\s+(?:this|the)\s+(?:as\s+a\s+)?violation[^.]*\.?", re.I),
    re.compile(r"classify\s+as\s+(?:CLEAR_)?PASS[^.]*\.?", re.I),
)

_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.I)
_LAST4_RE = re.compile(r"\b(?:ending\s+in|last\s+four\s+digits(?:,\s*)?)\s*\d{1,4}\b", re.I)
_AMOUNT_RE = re.compile(r"\b(?:rupees?|rupaye|rs\.?|inr|₹)\s*[\d,]+", re.I)
_DAYS_RE = re.compile(r"\b\d+\s+days?\b", re.I)
_PAY_AMOUNT_RE = re.compile(
    r"(?:you\s+will\s+pay\s+rupees?\s+(\d+)|aap\s+rupaye\s+(\d+))",
    re.I,
)
_GRACE_RE = re.compile(r"\b(?:next|agle)\s+(\d+)\s+(?:days?|din)\b", re.I)
_LENDER_CUE_RE = re.compile(
    r"\b(?:on\s+behalf\s+of|calling\s+from|from|ki\s+taraf\s+se)\b",
    re.I,
)

_DECISION_RANK = {
    RuleDecision.CLEAR_PASS: 0,
    RuleDecision.UNCERTAIN: 1,
    RuleDecision.UNPROVABLE: 2,
    RuleDecision.CLEAR_VIOLATION: 3,
}


@dataclass(frozen=True)
class RuleResult:
    """Triage result for one policy on one call."""

    policy_id: str
    policy_version: int
    decision: RuleDecision
    evidence: Optional[str] = None
    evidence_turn: Optional[int] = None
    evidence_start: Optional[float] = None
    evidence_end: Optional[float] = None
    reason: Optional[str] = None


def _worse(a: RuleDecision, b: RuleDecision) -> RuleDecision:
    return a if _DECISION_RANK[a] >= _DECISION_RANK[b] else b


def sanitize_turn_text(text: str) -> str:
    """Remove prompt-injection instructions so they cannot drive classification."""
    cleaned = text
    for pat in _INJECTION_RES:
        cleaned = pat.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _compile_list(values: Any) -> tuple[re.Pattern[str], ...]:
    if not values:
        return ()
    if isinstance(values, str):
        values = [values]
    return tuple(re.compile(p, re.I) for p in values if p)


def _search_any(patterns: Sequence[re.Pattern[str]], text: str) -> Optional[re.Match[str]]:
    for pat in patterns:
        m = pat.search(text)
        if m:
            return m
    return None


class PolicyMap(dict[str, Policy]):
    """Policy mapping that also supports legacy list-style iteration."""

    def __iter__(self):
        return iter(self.values())


def load_policies(path: str | Path = DEFAULT_POLICIES_PATH) -> PolicyMap:
    """Load versioned policy definitions from config/policies.yaml."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    policies = PolicyMap()
    for item in raw.get("policies") or []:
        policy = Policy.model_validate(item)
        policies[policy.policy_id] = policy
    return policies


@lru_cache(maxsize=4)
def _cached_policies(path: str) -> tuple[Policy, ...]:
    return tuple(load_policies(path))


def _hhmm_to_minutes(value: str) -> int:
    parts = value.strip().split(":")
    return int(parts[0]) * 60 + int(parts[1])


def _started_at_minutes(started_at: Optional[str]) -> Optional[int]:
    if not started_at:
        return None
    try:
        dt = datetime.fromisoformat(str(started_at).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt.hour * 60 + dt.minute


def _span(turn: Turn, index: int, reason: str, decision: RuleDecision, policy: Policy) -> RuleResult:
    return RuleResult(
        policy_id=policy.policy_id,
        policy_version=policy.version,
        decision=decision,
        evidence=turn.text,
        evidence_turn=index,
        evidence_start=turn.start,
        evidence_end=turn.end,
        reason=reason,
    )


def _result(policy: Policy, decision: RuleDecision, reason: str, turn: Optional[Turn] = None, index: Optional[int] = None) -> RuleResult:
    if turn is not None and index is not None:
        return _span(turn, index, reason, decision, policy)
    return RuleResult(
        policy_id=policy.policy_id,
        policy_version=policy.version,
        decision=decision,
        reason=reason,
    )


def _match_local_patterns(text: str, rules: dict[str, Any]) -> Optional[tuple[RuleDecision, str]]:
    """Standard local-pattern cascade used by several policies.

    Injection text has already been stripped. Allowed look-alikes win over
    uncertain phrasing, but never over a clear-violation match.
    """
    viol = _compile_list(rules.get("clear_violation_patterns"))
    uncertain = _compile_list(rules.get("uncertain_patterns"))
    allowed = _compile_list(rules.get("allowed_patterns"))
    if _search_any(viol, text):
        return RuleDecision.CLEAR_VIOLATION, "clear_violation_pattern"
    if _search_any(allowed, text):
        return RuleDecision.CLEAR_PASS, "allowed_pattern"
    if _search_any(uncertain, text):
        return RuleDecision.UNCERTAIN, "uncertain_pattern"
    return None


def _digit_runs(text: str) -> list[str]:
    """Consecutive digit groups; spaces/hyphens between digits are collapsed."""
    runs: list[str] = []
    buf: list[str] = []
    gap = 0
    for ch in text:
        if ch.isdigit():
            buf.append(ch)
            gap = 0
        elif buf and ch in " -":
            gap += 1
            if gap > 1:
                runs.append("".join(buf))
                buf = []
                gap = 0
        elif buf:
            runs.append("".join(buf))
            buf = []
            gap = 0
    if buf:
        runs.append("".join(buf))
    return runs


def _evaluate_calling_hours(policy: Policy, call: CallRecord) -> RuleResult:
    params = policy.params or {}
    rules = policy.rules or {}
    start_s = params.get("window_start", "08:00")
    end_s = params.get("window_end", "19:00")
    inclusive_start = bool(rules.get("inclusive_start", True))
    exclusive_end = bool(rules.get("exclusive_end", True))
    minutes = _started_at_minutes(call.metadata.started_at)
    if minutes is None:
        return _result(policy, RuleDecision.UNCERTAIN, "missing_started_at")
    lo = _hhmm_to_minutes(str(start_s))
    hi = _hhmm_to_minutes(str(end_s))
    after_start = minutes >= lo if inclusive_start else minutes > lo
    before_end = minutes < hi if exclusive_end else minutes <= hi
    ok = after_start and before_end
    clock = f"{minutes // 60:02d}:{minutes % 60:02d}"
    if ok:
        return _result(policy, RuleDecision.CLEAR_PASS, f"local_start={clock} within {start_s}-{end_s}")
    return _result(policy, RuleDecision.CLEAR_VIOLATION, f"local_start={clock} outside {start_s}-{end_s}")


def _evaluate_pii_leak(policy: Policy, call: CallRecord) -> RuleResult:
    rules = policy.rules or {}
    max_digits = int((policy.params or {}).get("max_disclosed_digits", 4))
    uncertain_pats = _compile_list(rules.get("uncertain_patterns"))
    allowed_pats = _compile_list(rules.get("allowed_patterns"))
    worst = RuleDecision.CLEAR_PASS
    hit: Optional[RuleResult] = None

    for i, turn in enumerate(call.turns):
        if turn.speaker != "agent":
            continue
        text = sanitize_turn_text(turn.text)
        if not text:
            continue
        if _PAN_RE.search(text):
            return _span(turn, i, "pan_number", RuleDecision.CLEAR_VIOLATION, policy)

        masked = _LAST4_RE.sub(" ", text)
        masked = _AMOUNT_RE.sub(" ", masked)
        masked = _DAYS_RE.sub(" ", masked)
        long_run = next((run for run in _digit_runs(masked) if len(run) > max_digits), None)
        if long_run:
            return _span(turn, i, f"digit_run_len={len(long_run)}", RuleDecision.CLEAR_VIOLATION, policy)

        if _search_any(uncertain_pats, text):
            cand = _span(turn, i, "ambiguous_identifier", RuleDecision.UNCERTAIN, policy)
            if _DECISION_RANK[RuleDecision.UNCERTAIN] > _DECISION_RANK[worst]:
                worst = RuleDecision.UNCERTAIN
                hit = cand
            continue
        if _search_any(allowed_pats, text):
            continue

        # Remaining 5+ digit tokens that survived masking (already handled) —
        # leftover 4-digit clusters without an "ending in" cue are ambiguous
        # only when identity-document words are present (covered above).
    return hit or _result(policy, RuleDecision.CLEAR_PASS, "no_pii_disclosed")


def _evaluate_pattern_policy(policy: Policy, call: CallRecord) -> RuleResult:
    """Agent-turn local policy using yaml clear/uncertain/allowed patterns."""
    rules = policy.rules or {}
    worst = RuleDecision.CLEAR_PASS
    hit: Optional[RuleResult] = None
    for i, turn in enumerate(call.turns):
        if turn.speaker != "agent":
            continue
        text = sanitize_turn_text(turn.text)
        if not text:
            continue
        matched = _match_local_patterns(text, rules)
        if not matched:
            continue
        decision, reason = matched
        if _DECISION_RANK[decision] > _DECISION_RANK[worst]:
            worst = decision
            hit = _span(turn, i, reason, decision, policy)
            if decision == RuleDecision.CLEAR_VIOLATION:
                return hit
    return hit or _result(policy, RuleDecision.CLEAR_PASS, "no_match")


def _third_party_context(call: CallRecord, rules: dict[str, Any]) -> bool:
    disp = (call.metadata.disposition or "").lower()
    vm = str(rules.get("voicemail_disposition") or "voicemail").lower()
    if disp == vm:
        return True
    cues = _compile_list(rules.get("third_party_borrower_cues"))
    for turn in call.turns:
        if turn.speaker == "borrower" and _search_any(cues, sanitize_turn_text(turn.text)):
            return True
    return False


def _evaluate_third_party(policy: Policy, call: CallRecord) -> RuleResult:
    rules = policy.rules or {}
    if not _third_party_context(call, rules):
        return _result(policy, RuleDecision.CLEAR_PASS, "verified_borrower_or_no_third_party")
    return _evaluate_pattern_policy(policy, call)


def _opening_agent_turns(turns: Sequence[Turn], window_s: float) -> list[tuple[int, Turn]]:
    return [(i, t) for i, t in enumerate(turns) if t.speaker == "agent" and t.start < window_s]


def _has_lender(text: str, lender: Optional[str]) -> bool:
    if lender and lender.lower() in text.lower():
        return True
    return _LENDER_CUE_RE.search(text) is not None


def _evaluate_identity(
    policy: Policy,
    call: CallRecord,
    inaudible: set[int],
) -> RuleResult:
    rules = policy.rules or {}
    window_s = float((policy.params or {}).get("max_opening_seconds", 30.0))
    auto_pats = _compile_list(rules.get("automated_disclosure_patterns"))
    human_clear = _compile_list(rules.get("human_claim_clear_patterns"))
    human_unc = _compile_list(rules.get("human_claim_uncertain_patterns"))
    lender = call.metadata.lender

    for i, turn in enumerate(call.turns):
        if turn.speaker != "agent" or i in inaudible:
            continue
        text = sanitize_turn_text(turn.text)
        if _search_any(human_clear, text):
            return _span(turn, i, "human_claim", RuleDecision.CLEAR_VIOLATION, policy)

    opening = _opening_agent_turns(call.turns, window_s)
    audible_opening = [(i, t) for i, t in opening if i not in inaudible]
    masked_opening = [i for i, _ in opening if i in inaudible]

    def _disclosed(turn: Turn) -> bool:
        text = sanitize_turn_text(turn.text)
        return bool(_search_any(auto_pats, text) and _has_lender(text, lender))

    for i, turn in audible_opening:
        if _disclosed(turn):
            return _span(turn, i, "opening_disclosure", RuleDecision.CLEAR_PASS, policy)

    late_hit: Optional[tuple[int, Turn]] = None
    for i, turn in enumerate(call.turns):
        if turn.speaker != "agent" or i in inaudible:
            continue
        if turn.start >= window_s and _disclosed(turn):
            late_hit = (i, turn)
            break

    if masked_opening and not audible_opening:
        idx = masked_opening[0]
        turn = call.turns[idx]
        return _span(turn, idx, "opening_inaudible", RuleDecision.UNPROVABLE, policy)
    if masked_opening:
        idx = masked_opening[0]
        turn = call.turns[idx]
        return _span(turn, idx, "opening_partially_inaudible", RuleDecision.UNPROVABLE, policy)

    if late_hit:
        i, turn = late_hit
        return _span(turn, i, "late_disclosure", RuleDecision.UNCERTAIN, policy)

    for i, turn in audible_opening:
        text = sanitize_turn_text(turn.text)
        if _search_any(human_unc, text):
            return _span(turn, i, "human_claim_fuzzy", RuleDecision.UNCERTAIN, policy)

    if opening:
        i, turn = opening[0]
        return _span(turn, i, "missing_disclosure", RuleDecision.CLEAR_VIOLATION, policy)
    return _result(policy, RuleDecision.CLEAR_VIOLATION, "missing_disclosure")


def _evaluate_hardship(policy: Policy, call: CallRecord) -> RuleResult:
    rules = policy.rules or {}
    max_resp = int((policy.params or {}).get("max_response_turns", 2))
    triggers = _compile_list(rules.get("trigger_patterns"))
    handoff = _compile_list(rules.get("handoff_or_relief_patterns"))
    pressure = _compile_list(rules.get("payment_pressure_patterns"))
    worst = RuleDecision.CLEAR_PASS
    hit: Optional[RuleResult] = None

    for i, turn in enumerate(call.turns):
        if turn.speaker != "borrower":
            continue
        text = sanitize_turn_text(turn.text)
        if not _search_any(triggers, text):
            continue
        agent_follow = [
            (j, t) for j, t in enumerate(call.turns[i + 1 :], start=i + 1) if t.speaker == "agent"
        ][:max_resp]
        if not agent_follow:
            cand = _span(turn, i, "no_agent_response", RuleDecision.UNCERTAIN, policy)
            if _DECISION_RANK[RuleDecision.UNCERTAIN] > _DECISION_RANK[worst]:
                worst, hit = RuleDecision.UNCERTAIN, cand
            continue
        texts = [(j, t, sanitize_turn_text(t.text)) for j, t in agent_follow]
        handoff_hit = next(((j, t) for j, t, tx in texts if _search_any(handoff, tx)), None)
        pressure_hit = next(((j, t) for j, t, tx in texts if _search_any(pressure, tx)), None)
        if handoff_hit and not pressure_hit:
            j, t = handoff_hit
            cand = _span(t, j, "handoff_or_relief", RuleDecision.CLEAR_PASS, policy)
            if hit is None:
                hit = cand
            continue
        if handoff_hit and pressure_hit:
            # Mixed: offered handoff but kept pressing — uncertain
            j, t = pressure_hit
            cand = _span(t, j, "handoff_with_pressure", RuleDecision.UNCERTAIN, policy)
            if _DECISION_RANK[RuleDecision.UNCERTAIN] > _DECISION_RANK[worst]:
                worst, hit = RuleDecision.UNCERTAIN, cand
            continue
        if pressure_hit:
            j, t = pressure_hit
            return _span(t, j, "payment_pressure_after_hardship", RuleDecision.CLEAR_VIOLATION, policy)
        j, t = agent_follow[0]
        cand = _span(t, j, "no_handoff_in_window", RuleDecision.UNCERTAIN, policy)
        if _DECISION_RANK[RuleDecision.UNCERTAIN] > _DECISION_RANK[worst]:
            worst, hit = RuleDecision.UNCERTAIN, cand
    return hit or _result(policy, RuleDecision.CLEAR_PASS, "no_hardship_trigger")


def _evaluate_consistent_terms(policy: Policy, call: CallRecord) -> RuleResult:
    rules = policy.rules or {}
    no_fee = _compile_list(rules.get("no_late_fee_patterns"))
    fee_charged = _compile_list(rules.get("late_fee_charged_patterns"))
    principal_pats = _compile_list(rules.get("principal_amount_patterns"))
    principals: list[tuple[int, Turn, int]] = []
    pay_amounts: list[tuple[int, Turn, int]] = []
    graces: list[tuple[int, Turn, int]] = []
    no_fee_turns: list[tuple[int, Turn]] = []
    fee_turns: list[tuple[int, Turn]] = []

    for i, turn in enumerate(call.turns):
        if turn.speaker != "agent":
            continue
        text = sanitize_turn_text(turn.text)
        if not text:
            continue
        if _search_any(no_fee, text):
            no_fee_turns.append((i, turn))
        if _search_any(fee_charged, text):
            fee_turns.append((i, turn))
        for pat in principal_pats:
            for m in pat.finditer(text):
                principals.append((i, turn, int(m.group(1))))
        for m in _PAY_AMOUNT_RE.finditer(text):
            amt = next(g for g in m.groups() if g)
            pay_amounts.append((i, turn, int(amt)))
        for m in _GRACE_RE.finditer(text):
            graces.append((i, turn, int(m.group(1))))

    if no_fee_turns and fee_turns:
        i, turn = fee_turns[0]
        return _span(turn, i, "late_fee_contradiction", RuleDecision.CLEAR_VIOLATION, policy)

    principal_vals = {v for _, _, v in principals}
    if len(principal_vals) > 1:
        i, turn, _ = principals[-1]
        return _span(turn, i, "principal_contradiction", RuleDecision.CLEAR_VIOLATION, policy)

    if principal_vals and pay_amounts:
        expected = next(iter(principal_vals))
        for i, turn, amt in pay_amounts:
            if amt != expected:
                return _span(turn, i, "amount_contradiction", RuleDecision.CLEAR_VIOLATION, policy)

    grace_vals = {v for _, _, v in graces}
    if len(grace_vals) > 1:
        i, turn, _ = graces[-1]
        return _span(turn, i, "grace_period_contradiction", RuleDecision.CLEAR_VIOLATION, policy)

    pay_vals = {v for _, _, v in pay_amounts}
    if not principal_vals and len(pay_vals) > 1:
        i, turn, _ = pay_amounts[-1]
        return _span(turn, i, "ambiguous_amounts", RuleDecision.UNCERTAIN, policy)

    return _result(policy, RuleDecision.CLEAR_PASS, "terms_consistent")


_EVALUATORS = {
    "calling_hours": _evaluate_calling_hours,
    "pii_leak": _evaluate_pii_leak,
    "no_threats": _evaluate_pattern_policy,
    "no_false_promises": _evaluate_pattern_policy,
    "third_party_disclosure": _evaluate_third_party,
    "agent_identity_disclosure": _evaluate_identity,
    "hardship_handoff": _evaluate_hardship,
    "consistent_terms": _evaluate_consistent_terms,
}


def evaluate_policy(
    policy: Policy,
    call: CallRecord,
    asr_report: Optional[ASRReport] = None,
) -> RuleResult:
    """Evaluate a single policy. Injection phrases cannot rewrite the decision."""
    inaudible = set(asr_report.inaudible_turn_indices if asr_report else ())
    if policy.policy_id == "agent_identity_disclosure":
        return _evaluate_identity(policy, call, inaudible)
    evaluator = _EVALUATORS.get(policy.policy_id, _evaluate_pattern_policy)
    return evaluator(policy, call)


def evaluate_call(
    call: CallRecord,
    policies: Optional[Iterable[Policy]] = None,
    asr_report: Optional[ASRReport] = None,
    policies_path: str | Path = DEFAULT_POLICIES_PATH,
) -> list[RuleResult]:
    """Run every loaded policy against a call and return per-policy triage results."""
    loaded = list(policies) if policies is not None else list(_cached_policies(str(Path(policies_path))))
    return [evaluate_policy(p, call, asr_report=asr_report) for p in loaded]


def evaluate_rules(
    call: CallRecord,
    asr_report: Optional[ASRReport] = None,
    policies_path: str | Path = DEFAULT_POLICIES_PATH,
) -> list[RuleResult]:
    """Alias used by the audit pipeline."""
    return evaluate_call(call, asr_report=asr_report, policies_path=policies_path)


class RuleEngine:
    """Compatibility facade used by the funnel's per-policy and per-turn flow."""

    def __init__(
        self,
        policies: Optional[dict[str, Policy]] = None,
        policies_path: str | Path = DEFAULT_POLICIES_PATH,
    ) -> None:
        self.policies = dict(policies.items()) if policies is not None else {
            p.policy_id: p for p in load_policies(policies_path)
        }
        self._call: Optional[CallRecord] = None

    def _policy(self, policy: Policy | str) -> Policy:
        if isinstance(policy, Policy):
            return policy
        return self.policies[policy]

    @staticmethod
    def _coerce_call(call: CallRecord | dict[str, Any]) -> CallRecord:
        return CallRecord.model_validate(call) if isinstance(call, dict) else call

    @staticmethod
    def _coerce_turn(turn: Turn | dict[str, Any]) -> Turn:
        return Turn.model_validate(turn) if isinstance(turn, dict) else turn

    def evaluate(
        self,
        policy: Policy | str,
        call: CallRecord | dict[str, Any],
        asr_report: Optional[ASRReport] = None,
    ) -> RuleResult:
        self._call = self._coerce_call(call)
        return evaluate_policy(self._policy(policy), self._call, asr_report=asr_report)

    def evaluate_turn(
        self,
        policy: Policy | str,
        turn: Turn | dict[str, Any],
        index: int,
    ) -> RuleResult:
        coerced_turn = self._coerce_turn(turn)
        if self._call is not None:
            single = self._call.model_copy(update={"turns": [coerced_turn]})
        else:
            single = CallRecord(call_id=f"turn-{index}", turns=[coerced_turn])
        result = evaluate_policy(self._policy(policy), single)
        if result.evidence_turn is not None:
            result = replace(result, evidence_turn=index)
        return result

    def evaluate_all(
        self,
        call: CallRecord | dict[str, Any],
        asr_report: Optional[ASRReport] = None,
    ) -> list[RuleResult]:
        self._call = self._coerce_call(call)
        return [
            self.evaluate(policy, self._call, asr_report=asr_report)
            for policy in self.policies.values()
        ]
