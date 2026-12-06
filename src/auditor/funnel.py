"""LLM funnel: select uncertain work, call the model, ground evidence, merge.

The rule layer is the final authority on clear violations.  The funnel only
sends genuinely uncertain segments and call-level checks to the LLM, plus a
configurable random sample of rule-layer CLEAR_PASS segments so the miss rate
can be measured.  Every quoted evidence span is verified against the transcript
before it can influence a verdict.
"""
from __future__ import annotations

import asyncio
import hashlib
import random
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .asr_signals import analyze_call
from .llm_client import LLMClient, LLMError, LLMRequest, PolicyVerdict
from .models import (
    CallRecord,
    Policy,
    PolicyType,
    RuleDecision,
    VerdictResult,
    VerdictValue,
)
from .prompts import DEFAULT_PROMPT_STYLE, PromptItem, PromptStyle, build_prompts
from .rules import RuleEngine, RuleResult
from .ledger import now_iso


# ------------------------------------------------------------------ config
@dataclass
class FunnelConfig:
    """Tunable funnel behavior."""

    prompt_style: str = DEFAULT_PROMPT_STYLE
    clear_pass_sample_rate: float = 0.05
    sample_seed: int = 2026
    apply_sampled_llm: bool = False
    max_transcript_chars: int = 12000
    context_turns: int = 1
    max_tokens: int = 1200

    def __post_init__(self) -> None:
        self.clear_pass_sample_rate = max(0.0, min(1.0, float(self.clear_pass_sample_rate)))
        PromptStyle(self.prompt_style)


@dataclass
class FunnelResult:
    """Final per-policy verdicts plus funnel cost/quality telemetry."""

    call_id: str
    prompt_style: str
    verdicts: dict[str, VerdictResult] = field(default_factory=dict)
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    errors: list[str] = field(default_factory=list)
    sampled_clear_passes: list[str] = field(default_factory=list)
    ungrounded_quotes: int = 0
    blocked_overrides: int = 0
    samples: list[dict[str, Any]] = field(default_factory=list)
    work_items: list[dict[str, Any]] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def final_verdicts(self) -> dict[str, VerdictResult]:
        return self.verdicts

    def miss_rate(self) -> Optional[float]:
        """Share of sampled CLEAR_PASS segments the LLM flagged as violations."""
        if not self.samples:
            return None
        misses = sum(
            1 for sample in self.samples
            if sample.get("llm_verdict") == VerdictValue.VIOLATION.value
        )
        return misses / len(self.samples)

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "prompt_style": self.prompt_style,
            "verdicts": {pid: v.model_dump(mode="json") for pid, v in self.verdicts.items()},
            "llm_calls": self.llm_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "latency_ms": self.latency_ms,
            "errors": list(self.errors),
            "sampled_clear_passes": list(self.sampled_clear_passes),
            "ungrounded_quotes": self.ungrounded_quotes,
            "blocked_overrides": self.blocked_overrides,
            "samples": list(self.samples),
            "work_items": list(self.work_items),
            "miss_rate": self.miss_rate(),
        }


# ------------------------------------------------------------------ helpers
def _coerce_policy(policy: Policy | dict[str, Any]) -> Policy:
    return policy if isinstance(policy, Policy) else Policy.model_validate(policy)


def _policy_list(policies: dict[str, Policy] | Iterable[Policy]) -> list[Policy]:
    values = policies.values() if isinstance(policies, dict) else policies
    return [_coerce_policy(policy) for policy in values]


def _turn_field(turn: Any, name: str, default: Any = None) -> Any:
    if isinstance(turn, dict):
        return turn.get(name, default)
    return getattr(turn, name, default)


def _policy_type(policy: Policy) -> str:
    value = policy.type
    return value.value if isinstance(value, PolicyType) else str(value)


def _is_call_level(policy: Policy) -> bool:
    # third_party_disclosure is configured as local but needs call context.
    return _policy_type(policy) == PolicyType.CALL.value or policy.policy_id == "third_party_disclosure"


def _seed_random(*parts: Any) -> random.Random:
    digest = hashlib.sha256(":".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _sample_indices(
    call_id: str,
    policy_id: str,
    indices: list[int],
    rate: float,
    seed: int,
) -> list[int]:
    if rate <= 0.0 or not indices:
        return []
    if rate >= 1.0:
        return list(indices)
    rng = _seed_random(seed, call_id, policy_id, "sample")
    return [index for index in indices if rng.random() < rate]


def _make_verdict(
    call_id: str,
    policy: Policy,
    verdict: VerdictValue,
    model: str,
    *,
    evidence: Optional[str] = None,
    evidence_turn: Optional[int] = None,
    evidence_start: Optional[float] = None,
    evidence_end: Optional[float] = None,
    rule_decision: Optional[RuleDecision] = None,
    latency_ms: Optional[float] = None,
) -> VerdictResult:
    return VerdictResult(
        call_id=call_id,
        policy_id=policy.policy_id,
        policy_version=policy.version,
        model=model,
        verdict=verdict,
        evidence=evidence,
        evidence_turn=evidence_turn,
        evidence_start=evidence_start,
        evidence_end=evidence_end,
        rule_decision=rule_decision,
        latency_ms=latency_ms,
        created_at=now_iso(),
    )


def _normalize(text: str) -> str:
    value = unicodedata.normalize("NFKC", text or "").lower()
    value = value.replace("\u2019", "'").replace("\u2018", "'")
    value = value.replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", value).strip()


def _normalize_loose(text: str) -> str:
    return re.sub(r"[^\w\s]", "", _normalize(text)).strip()


def verify_evidence(
    call: CallRecord | dict[str, Any],
    evidence: Optional[str],
    turn_hint: Optional[int] = None,
) -> tuple[bool, Optional[str], Optional[int], Optional[float], Optional[float]]:
    """Verify an evidence quote is an exact/normalized substring of a turn."""
    turns = getattr(call, "turns", None)
    if turns is None and isinstance(call, dict):
        turns = call.get("turns", [])
    turns = list(turns or [])
    if not evidence or not evidence.strip():
        return False, None, None, None, None

    # Prefer the turn the model named, then fall back to searching the call.
    if turn_hint is not None and 0 <= int(turn_hint) < len(turns):
        hint_turn = turns[int(turn_hint)]
        hint_text = str(_turn_field(hint_turn, "text", "") or "")
        if evidence in hint_text or _normalize(evidence) in _normalize(hint_text):
            return (
                True, evidence, int(turn_hint),
                float(_turn_field(hint_turn, "start", 0.0)),
                float(_turn_field(hint_turn, "end", 0.0)),
            )

    for index, turn in enumerate(turns):
        text = str(_turn_field(turn, "text", "") or "")
        if evidence in text:
            return True, evidence, index, float(_turn_field(turn, "start", 0.0)), float(_turn_field(turn, "end", 0.0))

    evidence_norm = _normalize(evidence)
    evidence_loose = _normalize_loose(evidence)

    for index, turn in enumerate(turns):
        text = str(_turn_field(turn, "text", "") or "")
        if evidence_norm and evidence_norm in _normalize(text):
            return True, evidence, index, float(_turn_field(turn, "start", 0.0)), float(_turn_field(turn, "end", 0.0))

    for index, turn in enumerate(turns):
        text = str(_turn_field(turn, "text", "") or "")
        if evidence_loose and evidence_loose in _normalize_loose(text):
            return True, evidence, index, float(_turn_field(turn, "start", 0.0)), float(_turn_field(turn, "end", 0.0))

    joined = _normalize(" ".join(str(_turn_field(t, "text", "") or "") for t in turns))
    if evidence_norm and evidence_norm in joined:
        prefix = evidence_norm[:30]
        for index, turn in enumerate(turns):
            text = str(_turn_field(turn, "text", "") or "")
            if prefix and prefix in _normalize(text):
                return True, evidence, index, float(_turn_field(turn, "start", 0.0)), float(_turn_field(turn, "end", 0.0))
        return True, evidence, None, None, None

    return False, None, None, None, None


# ------------------------------------------------------------------ selection
def select_work(
    call: CallRecord | dict[str, Any],
    policies: dict[str, Policy] | Iterable[Policy],
    *,
    engine: RuleEngine | None = None,
    asr_report: Any = None,
    config: FunnelConfig | None = None,
) -> tuple[list[PromptItem], dict[str, VerdictResult]]:
    """Decide which policies need the LLM and resolve the rest deterministically."""
    config = config or FunnelConfig()
    policies_list = _policy_list(policies)
    engine = engine or RuleEngine(policies={p.policy_id: p for p in policies_list})
    call_id = str(getattr(call, "call_id", None) or (call.get("call_id") if isinstance(call, dict) else ""))
    turns = list(getattr(call, "turns", None) or (call.get("turns", []) if isinstance(call, dict) else []))
    masked = set(getattr(asr_report, "masked_turn_indices", None) or []) if asr_report is not None else set()

    work_items: list[PromptItem] = []
    resolved: dict[str, VerdictResult] = {}

    for policy in policies_list:
        policy_type = _policy_type(policy)
        if policy_type == PolicyType.METADATA.value:
            rule = engine.evaluate(policy, call, asr_report=asr_report)
            if rule.decision == RuleDecision.CLEAR_VIOLATION:
                resolved[policy.policy_id] = _make_verdict(
                    call_id, policy, VerdictValue.VIOLATION, "rule-engine",
                    rule_decision=rule.decision,
                )
            elif rule.decision == RuleDecision.CLEAR_PASS:
                resolved[policy.policy_id] = _make_verdict(
                    call_id, policy, VerdictValue.PASS, "rule-engine",
                    rule_decision=rule.decision,
                )
            else:
                resolved[policy.policy_id] = _make_verdict(
                    call_id, policy, VerdictValue.UNPROVABLE, "rule-engine",
                    rule_decision=rule.decision,
                )
            continue

        if _is_call_level(policy):
            rule = engine.evaluate(policy, call, asr_report=asr_report)
            if rule.decision == RuleDecision.CLEAR_VIOLATION:
                resolved[policy.policy_id] = _make_verdict(
                    call_id, policy, VerdictValue.VIOLATION, "rule-engine",
                    evidence=rule.evidence, evidence_turn=rule.evidence_turn,
                    evidence_start=rule.evidence_start, evidence_end=rule.evidence_end,
                    rule_decision=rule.decision,
                )
            elif rule.decision == RuleDecision.UNPROVABLE:
                resolved[policy.policy_id] = _make_verdict(
                    call_id, policy, VerdictValue.UNPROVABLE, "rule-engine",
                    rule_decision=rule.decision,
                )
            elif rule.decision == RuleDecision.CLEAR_PASS:
                if _sample_indices(
                    call_id, policy.policy_id, [0],
                    config.clear_pass_sample_rate, config.sample_seed,
                ):
                    work_items.append(
                        PromptItem(
                            policy=policy, scope="call", turn_indices=(),
                            kind="sample", rule_reason=rule.reason,
                        )
                    )
                    resolved[policy.policy_id] = _make_verdict(
                        call_id, policy, VerdictValue.PASS, "rule-engine",
                        rule_decision=rule.decision,
                    )
                else:
                    resolved[policy.policy_id] = _make_verdict(
                        call_id, policy, VerdictValue.PASS, "rule-engine",
                        rule_decision=rule.decision,
                    )
            else:
                work_items.append(
                    PromptItem(
                        policy=policy, scope="call", turn_indices=(),
                        kind="uncertain", rule_reason=rule.reason,
                    )
                )
            continue

        per_turn: list[tuple[int, RuleResult]] = []
        for index, turn in enumerate(turns):
            speaker = str(_turn_field(turn, "speaker", "") or "")
            if speaker != "agent" or index in masked:
                continue
            per_turn.append((index, engine.evaluate_turn(policy, turn, index)))

        violations = [(index, result) for index, result in per_turn if result.decision == RuleDecision.CLEAR_VIOLATION]
        uncertain = [(index, result) for index, result in per_turn if result.decision == RuleDecision.UNCERTAIN]
        passes = [(index, result) for index, result in per_turn if result.decision == RuleDecision.CLEAR_PASS]

        if violations:
            index, rule = violations[0]
            resolved[policy.policy_id] = _make_verdict(
                call_id, policy, VerdictValue.VIOLATION, "rule-engine",
                evidence=rule.evidence, evidence_turn=rule.evidence_turn,
                evidence_start=rule.evidence_start, evidence_end=rule.evidence_end,
                rule_decision=rule.decision,
            )
        elif uncertain:
            work_items.append(
                PromptItem(
                    policy=policy, scope="local",
                    turn_indices=tuple(index for index, _ in uncertain),
                    kind="uncertain", rule_reason=uncertain[0][1].reason,
                )
            )
        elif passes:
            sample_indices = _sample_indices(
                call_id, policy.policy_id, [index for index, _ in passes],
                config.clear_pass_sample_rate, config.sample_seed,
            )
            resolved[policy.policy_id] = _make_verdict(
                call_id, policy, VerdictValue.PASS, "rule-engine",
                rule_decision=RuleDecision.CLEAR_PASS,
            )
            if sample_indices:
                work_items.append(
                    PromptItem(
                        policy=policy, scope="local",
                        turn_indices=tuple(sample_indices),
                        kind="sample", rule_reason="CLEAR_PASS_SAMPLE",
                    )
                )
        else:
            resolved[policy.policy_id] = _make_verdict(
                call_id, policy, VerdictValue.PASS, "rule-engine",
                rule_decision=RuleDecision.CLEAR_PASS,
            )

    return work_items, resolved


# ------------------------------------------------------------------ execution
async def run_funnel(
    call: CallRecord | dict[str, Any],
    policies: dict[str, Policy] | Iterable[Policy],
    llm_client: LLMClient,
    config: FunnelConfig | None = None,
    *,
    asr_report: Any = None,
    engine: RuleEngine | None = None,
) -> FunnelResult:
    """Run the full rule -> LLM -> merge funnel for one call."""
    config = config or FunnelConfig()
    policies_list = _policy_list(policies)
    call_id = str(getattr(call, "call_id", None) or (call.get("call_id") if isinstance(call, dict) else ""))
    if asr_report is None:
        asr_report = analyze_call(call)

    if getattr(asr_report, "classification", None) == "UNAUDITABLE":
        result = FunnelResult(call_id=call_id, prompt_style=config.prompt_style)
        for policy in policies_list:
            result.verdicts[policy.policy_id] = _make_verdict(
                call_id, policy, VerdictValue.UNINTELLIGIBLE, "rule-engine",
                rule_decision=RuleDecision.UNCERTAIN,
            )
        return result

    work_items, verdicts = select_work(
        call, policies_list, engine=engine, asr_report=asr_report, config=config
    )
    result = FunnelResult(call_id=call_id, prompt_style=config.prompt_style, verdicts=dict(verdicts))
    result.work_items = [
        {
            "policy_id": item.policy.policy_id,
            "scope": item.scope,
            "kind": item.kind,
            "turn_indices": list(item.turn_indices),
        }
        for item in work_items
    ]
    result.sampled_clear_passes = [
        item.policy.policy_id for item in work_items if item.kind == "sample"
    ]

    if not work_items:
        return result

    bundles = build_prompts(
        config.prompt_style,
        call,
        work_items,
        max_transcript_chars=config.max_transcript_chars,
        context_turns=config.context_turns,
    )
    llm_verdicts: dict[
        str,
        tuple[
            PolicyVerdict,
            bool,
            Optional[str],
            Optional[int],
            Optional[float],
            Optional[float],
            str,
            float,
        ],
    ] = {}

    for bundle in bundles:
        request = LLMRequest(
            call_id=call_id,
            prompt=bundle.prompt,
            policy_ids=bundle.policy_ids,
            policy_versions=bundle.policy_versions,
            model=llm_client.model_id,
            prompt_style=bundle.style,
            scope=bundle.scope,
            turn_indices=bundle.turn_indices,
            metadata={},
            system=bundle.system,
            max_tokens=config.max_tokens,
        )
        try:
            llm_result = await llm_client.complete(request)
        except LLMError as exc:
            result.errors.append(f"{bundle.scope}: {type(exc).__name__}: {exc}")
            continue
        except Exception as exc:  # never let a provider bug kill the call
            result.errors.append(f"{bundle.scope}: {type(exc).__name__}: {exc}")
            continue

        result.llm_calls += 1
        result.input_tokens += int(llm_result.input_tokens)
        result.output_tokens += int(llm_result.output_tokens)
        result.latency_ms += float(llm_result.latency_ms)

        for policy_verdict in llm_result.verdicts:
            if policy_verdict.policy_id not in bundle.policy_ids:
                result.errors.append(
                    f"model returned unexpected policy {policy_verdict.policy_id} in {bundle.scope}"
                )
                continue
            grounded, evidence, turn_index, start, end = verify_evidence(
                call, policy_verdict.evidence, policy_verdict.turn
            )
            verdict = policy_verdict.verdict
            if verdict == VerdictValue.VIOLATION and not grounded:
                result.ungrounded_quotes += 1
                verdict = VerdictValue.UNPROVABLE
                evidence, turn_index, start, end = None, None, None, None
            elif verdict != VerdictValue.VIOLATION and evidence and not grounded:
                result.ungrounded_quotes += 1
                evidence, turn_index, start, end = None, None, None, None
            llm_verdicts[policy_verdict.policy_id] = (
                PolicyVerdict(
                    policy_id=policy_verdict.policy_id,
                    verdict=verdict,
                    evidence=evidence,
                    turn=turn_index,
                    confidence=policy_verdict.confidence,
                    reason=policy_verdict.reason,
                ),
                grounded,
                evidence,
                turn_index,
                start,
                end,
                llm_result.model or llm_client.model_id,
                float(llm_result.latency_ms),
            )

    for item in work_items:
        policy_id = item.policy.policy_id
        llm_payload = llm_verdicts.get(policy_id)
        existing = result.verdicts.get(policy_id)

        if item.kind == "sample":
            sample = {
                "policy_id": policy_id,
                "turn_indices": list(item.turn_indices),
                "rule_verdict": existing.verdict.value if existing else VerdictValue.PASS.value,
                "llm_verdict": llm_payload[0].verdict.value if llm_payload else None,
                "grounded": llm_payload[1] if llm_payload else False,
            }
            result.samples.append(sample)
            if (
                config.apply_sampled_llm
                and llm_payload is not None
                and llm_payload[0].verdict == VerdictValue.VIOLATION
                and llm_payload[1]
            ):
                result.verdicts[policy_id] = _make_verdict(
                    call_id, item.policy, VerdictValue.VIOLATION, llm_payload[6],
                    evidence=llm_payload[2], evidence_turn=llm_payload[3],
                    evidence_start=llm_payload[4], evidence_end=llm_payload[5],
                    rule_decision=RuleDecision.CLEAR_PASS, latency_ms=llm_payload[7],
                )
            continue

        if existing is not None and existing.verdict == VerdictValue.VIOLATION:
            result.blocked_overrides += 1
            continue

        if llm_payload is None:
            result.verdicts[policy_id] = _make_verdict(
                call_id, item.policy, VerdictValue.UNINTELLIGIBLE, llm_client.model_id,
                rule_decision=RuleDecision.UNCERTAIN,
            )
            continue

        policy_verdict, grounded, evidence, turn_index, start, end, model, latency_ms = llm_payload
        result.verdicts[policy_id] = _make_verdict(
            call_id, item.policy, policy_verdict.verdict, model,
            evidence=evidence, evidence_turn=turn_index,
            evidence_start=start, evidence_end=end,
            rule_decision=RuleDecision.UNCERTAIN, latency_ms=latency_ms,
        )

    for policy in policies_list:
        if policy.policy_id not in result.verdicts:
            result.verdicts[policy.policy_id] = _make_verdict(
                call_id, policy, VerdictValue.UNPROVABLE, "rule-engine",
                rule_decision=RuleDecision.UNCERTAIN,
            )
    return result


def run_funnel_sync(*args: Any, **kwargs: Any) -> FunnelResult:
    """Synchronous wrapper for scripts and tests."""
    return asyncio.run(run_funnel(*args, **kwargs))


def persist_verdicts(con: Any, result: FunnelResult) -> int:
    """Write final verdicts to the ``verdicts`` table (caller owns commit)."""
    count = 0
    for verdict in result.verdicts.values():
        con.execute(
            "INSERT OR REPLACE INTO verdicts "
            "(call_id, policy_id, policy_version, model, verdict, evidence, latency_ms, created_at) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (
                verdict.call_id,
                verdict.policy_id,
                verdict.policy_version,
                verdict.model,
                verdict.verdict.value,
                verdict.evidence,
                verdict.latency_ms,
                verdict.created_at or now_iso(),
            ),
        )
        count += 1
    return count


write_verdicts = persist_verdicts


def funnel_metrics(results: Iterable[FunnelResult]) -> dict[str, Any]:
    """Aggregate simple cost/quality telemetry over many funnel runs."""
    items = list(results)
    calls = len(items)
    samples = [sample for item in items for sample in item.samples]
    misses = sum(
        1 for sample in samples if sample.get("llm_verdict") == VerdictValue.VIOLATION.value
    )
    return {
        "calls": calls,
        "llm_calls": sum(item.llm_calls for item in items),
        "input_tokens": sum(item.input_tokens for item in items),
        "output_tokens": sum(item.output_tokens for item in items),
        "total_tokens": sum(item.total_tokens for item in items),
        "tokens_per_call": (sum(item.total_tokens for item in items) / calls) if calls else 0.0,
        "latency_ms": sum(item.latency_ms for item in items),
        "errors": sum(len(item.errors) for item in items),
        "ungrounded_quotes": sum(item.ungrounded_quotes for item in items),
        "blocked_overrides": sum(item.blocked_overrides for item in items),
        "sampled_clear_passes": sum(len(item.sampled_clear_passes) for item in items),
        "sample_miss_rate": (misses / len(samples)) if samples else None,
    }
