"""Async audit worker pool, atomic persistence, recovery, and DLQ replay.

A call is audited in three stages:

1. load the transcript and run the ASR gate;
2. run the rule -> LLM funnel (the funnel is allowed to fail);
3. write verdicts, review items, and the ledger transition in one SQLite
   transaction.

Any exception is contained per call: the ledger becomes FAILED and the call is
pushed to the DLQ.  One malformed call can never take down a worker.
"""
from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

from . import db, ledger, resilience
from .asr_signals import analyze_call
from .funnel import FunnelConfig, FunnelResult, run_funnel
from .ledger import now_iso
from .llm_client import LLMClient, LLMError
from .models import (
    CallMetadata,
    CallRecord,
    LedgerState,
    Policy,
    PolicyType,
    ReviewReason,
    RuleDecision,
    Turn,
    VerdictResult,
    VerdictValue,
)
from .rules import RuleEngine, load_policies

logger = logging.getLogger(__name__)

DEFAULT_WORKER_COUNT = 60
DEFAULT_QUEUE_MAXSIZE = 0
DEFAULT_RECONCILE_INTERVAL_S = 60.0
DEFAULT_DLQ_REPLAY_INTERVAL_S = 600.0
DEFAULT_STUCK_TIMEOUT_S = 600
FAST_POLICY_IDS = frozenset({"no_threats", "pii_leak", "no_false_promises"})

_DECISION_RANK = {
    RuleDecision.CLEAR_PASS: 0,
    RuleDecision.UNCERTAIN: 1,
    RuleDecision.UNPROVABLE: 2,
    RuleDecision.CLEAR_VIOLATION: 3,
}


class AuditError(Exception):
    """Raised when a call cannot be audited or persisted."""


@dataclass
class AuditConfig:
    """Tunable worker, retry, reconciliation, and DLQ settings."""

    worker_count: int = DEFAULT_WORKER_COUNT
    queue_maxsize: int = DEFAULT_QUEUE_MAXSIZE
    reconcile_interval_s: float = DEFAULT_RECONCILE_INTERVAL_S
    dlq_replay_interval_s: float = DEFAULT_DLQ_REPLAY_INTERVAL_S
    stuck_timeout_s: int = DEFAULT_STUCK_TIMEOUT_S
    max_retries: int = resilience.DEFAULT_MAX_RETRIES
    base_delay_s: float = resilience.DEFAULT_BASE_DELAY_S
    max_delay_s: float = resilience.DEFAULT_MAX_DELAY_S
    failure_threshold: int = resilience.DEFAULT_FAILURE_THRESHOLD
    recovery_timeout_s: float = resilience.DEFAULT_RECOVERY_TIMEOUT_S
    dlq_alert_threshold: int = resilience.DEFAULT_DLQ_ALERT_THRESHOLD
    dlq_max_replays: int = 3
    dlq_max_age_hours: float = 24.0
    prompt_style: str = "grouped"
    clear_pass_sample_rate: float = 0.0
    max_transcript_chars: int = 12000
    context_turns: int = 1
    max_tokens: int = 1200
    retry_enabled: bool = True
    enable_reconcile_loop: bool = True
    enable_dlq_replay_loop: bool = True
    # Common aliases accepted by tests and service configuration.
    base_delay: Optional[float] = None
    max_delay: Optional[float] = None
    concurrency: Optional[int] = None
    queue_size: Optional[int] = None
    recovery_timeout: Optional[float] = None
    failure_limit: Optional[int] = None
    dlq_threshold: Optional[int] = None

    def __post_init__(self) -> None:
        if self.base_delay is not None:
            self.base_delay_s = float(self.base_delay)
        if self.max_delay is not None:
            self.max_delay_s = float(self.max_delay)
        if self.concurrency is not None:
            self.worker_count = int(self.concurrency)
        if self.queue_size is not None:
            self.queue_maxsize = int(self.queue_size)
        if self.recovery_timeout is not None:
            self.recovery_timeout_s = float(self.recovery_timeout)
        if self.failure_limit is not None:
            self.failure_threshold = int(self.failure_limit)
        if self.dlq_threshold is not None:
            self.dlq_alert_threshold = int(self.dlq_threshold)
        self.worker_count = max(1, int(self.worker_count))
        self.queue_maxsize = max(0, int(self.queue_maxsize))
        self.reconcile_interval_s = max(0.01, float(self.reconcile_interval_s))
        self.dlq_replay_interval_s = max(0.01, float(self.dlq_replay_interval_s))
        self.stuck_timeout_s = max(0, int(self.stuck_timeout_s))
        self.max_retries = max(0, int(self.max_retries))
        self.base_delay_s = max(0.0, float(self.base_delay_s))
        self.max_delay_s = max(0.0, float(self.max_delay_s))
        self.failure_threshold = max(1, int(self.failure_threshold))
        self.recovery_timeout_s = max(0.0, float(self.recovery_timeout_s))
        self.dlq_alert_threshold = max(0, int(self.dlq_alert_threshold))
        self.dlq_max_replays = max(0, int(self.dlq_max_replays))
        self.dlq_max_age_hours = max(0.0, float(self.dlq_max_age_hours))
        self.max_transcript_chars = max(1000, int(self.max_transcript_chars))
        self.context_turns = max(0, int(self.context_turns))
        self.max_tokens = max(1, int(self.max_tokens))

    def funnel_config(self) -> FunnelConfig:
        return FunnelConfig(
            prompt_style=self.prompt_style,
            clear_pass_sample_rate=self.clear_pass_sample_rate,
            max_transcript_chars=self.max_transcript_chars,
            context_turns=self.context_turns,
            max_tokens=self.max_tokens,
        )


# Compatibility aliases.
AuditWorkerConfig = AuditConfig
WorkerConfig = AuditConfig


@dataclass
class AuditOutcome:
    """Result of auditing one call."""
    call_id: str
    state: LedgerState
    audibility: str
    coverage: float
    verdicts: dict[str, VerdictResult] = field(default_factory=dict)
    review_reasons: tuple[str, ...] = ()
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    errors: tuple[str, ...] = ()
    duration_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return self.state != LedgerState.FAILED

    @property
    def error(self) -> Optional[str]:
        return self.errors[0] if self.errors else None

    @property
    def violations(self) -> list[VerdictResult]:
        return [v for v in self.verdicts.values() if v.verdict == VerdictValue.VIOLATION]

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "state": self.state.value,
            "audibility": self.audibility,
            "coverage": self.coverage,
            "verdicts": {pid: v.model_dump(mode="json") for pid, v in self.verdicts.items()},
            "review_reasons": list(self.review_reasons),
            "llm_calls": self.llm_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "errors": list(self.errors),
            "duration_ms": self.duration_ms,
            "ok": self.ok,
        }


class PartialAuditResult(dict):
    """Dict-compatible partial-audit result with attribute access."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def to_dict(self) -> dict[str, Any]:
        return dict(self)

    def __await__(self) -> Any:
        async def _identity() -> "PartialAuditResult":
            return self

        return _identity().__await__()


# ------------------------------------------------------------------ helpers
def _coerce_policies(
    policies: Optional[dict[str, Policy] | Iterable[Policy] | str | Path],
) -> list[Policy]:
    if policies is None:
        return list(load_policies())
    if isinstance(policies, (str, Path)):
        return list(load_policies(policies))
    values = policies.values() if isinstance(policies, dict) else policies
    result: list[Policy] = []
    for policy in values:
        result.append(policy if isinstance(policy, Policy) else Policy.model_validate(policy))
    return result


def ensure_policies(
    con: sqlite3.Connection,
    policies: Optional[dict[str, Policy] | Iterable[Policy] | str | Path] = None,
) -> list[Policy]:
    """Load policies and make sure their versions exist in SQLite for FKs."""
    loaded = _coerce_policies(policies)
    with con:
        for policy in loaded:
            con.execute(
                "INSERT OR IGNORE INTO policies "
                "(policy_id, version, type, text, active_from, params_json) "
                "VALUES (?,?,?,?,?,?)",
                (
                    policy.policy_id,
                    int(policy.version),
                    policy.type.value if isinstance(policy.type, PolicyType) else str(policy.type),
                    policy.text,
                    str(policy.active_from),
                    json.dumps(policy.params, sort_keys=True) if policy.params else None,
                ),
            )
    return loaded


sync_policies = ensure_policies


def load_call(con: sqlite3.Connection, call_id: str) -> CallRecord:
    """Load a call and its transcript as a :class:`CallRecord`."""
    row = con.execute(
        "SELECT c.call_id, c.campaign_id, c.bot_version, c.started_at, c.ended_at, "
        "c.language, c.due_date, c.telephony_disposition, c.recording_url, "
        "c.agent_id, c.org_id, c.installment_id, c.source, t.turns_json "
        "FROM calls c LEFT JOIN transcripts t USING(call_id) WHERE c.call_id = ?",
        (call_id,),
    ).fetchone()
    if row is None:
        raise AuditError(f"call {call_id!r} not found")
    turns_payload = json.loads(row[13]) if row[13] else []
    turns = [turn if isinstance(turn, Turn) else Turn.model_validate(turn) for turn in turns_payload]
    metadata = CallMetadata(
        campaign_id=row[1],
        bot_version=row[2],
        started_at=row[3],
        ended_at=row[4],
        duration_s=sum(turn.duration for turn in turns) or None,
        language=row[5],
        due_date=row[6],
        disposition=row[7],
        recording_url=row[8],
        agent_id=row[9],
        org_id=row[10],
        installment_id=row[11],
    )
    return CallRecord(
        call_id=row[0],
        metadata=metadata,
        turns=turns,
        source=row[12] or "synthetic",
    )


load_call_record = load_call


def _coerce_call(con: sqlite3.Connection, call: CallRecord | dict[str, Any] | str) -> CallRecord:
    if isinstance(call, CallRecord):
        return call
    if isinstance(call, dict):
        return CallRecord.model_validate(call)
    return load_call(con, str(call))


def _run_in_tx(con: sqlite3.Connection, fn: Any) -> Any:
    if con.in_transaction:
        con.execute("SAVEPOINT audit_sp")
        try:
            result = fn()
        except Exception:
            con.execute("ROLLBACK TO SAVEPOINT audit_sp")
            con.execute("RELEASE SAVEPOINT audit_sp")
            raise
        con.execute("RELEASE SAVEPOINT audit_sp")
        return result
    with con:
        return fn()


def _review_reasons(asr_report: Any, verdicts: dict[str, VerdictResult]) -> tuple[str, ...]:
    reasons: list[str] = []

    def add(reason: str) -> None:
        if reason and reason not in reasons:
            reasons.append(reason)

    for reason in getattr(asr_report, "review_reasons", ()) or ():
        add(reason.value if isinstance(reason, ReviewReason) else str(reason))
    if getattr(asr_report, "audibility", None) is not None:
        audibility = getattr(asr_report.audibility, "value", asr_report.audibility)
        if str(audibility) == "PARTIAL":
            add(ReviewReason.PARTIAL.value)
        elif str(audibility) == "UNAUDITABLE" and not reasons:
            add(ReviewReason.LOW_COVERAGE.value)
    for policy_id in getattr(asr_report, "unprovable_policies", ()) or ():
        add(ReviewReason.UNPROVABLE_DISCLOSURE.value)
    for verdict in verdicts.values():
        if verdict.verdict == VerdictValue.VIOLATION:
            add(ReviewReason.VIOLATION.value)
        elif verdict.verdict == VerdictValue.UNPROVABLE:
            add(ReviewReason.UNPROVABLE_DISCLOSURE.value)
    return tuple(reasons)


def _ledger_reason(asr_report: Any) -> Optional[str]:
    audibility = getattr(asr_report.audibility, "value", asr_report.audibility)
    if str(audibility) == "UNAUDITABLE":
        return getattr(asr_report, "dominant_reason", None) or "LOW_COVERAGE"
    if str(audibility) == "PARTIAL":
        return "PARTIAL_COVERAGE"
    return None


def _persist_success(
    con: sqlite3.Connection,
    outcome: AuditOutcome,
    target: LedgerState,
    ledger_reason: Optional[str],
    review_reasons: tuple[str, ...],
) -> None:
    def _op() -> None:
        for verdict in outcome.verdicts.values():
            con.execute(
                "INSERT OR IGNORE INTO verdicts "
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
        for reason in review_reasons:
            con.execute(
                "INSERT OR IGNORE INTO review_items (call_id, reason, status, created_at) "
                "VALUES (?,?,?,?)",
                (outcome.call_id, reason, "OPEN", now_iso()),
            )

        current, _, _ = ledger.get_state(con, outcome.call_id)
        if current != target:
            if current == LedgerState.FAILED:
                ledger.transition(con, outcome.call_id, LedgerState.RECEIVED, reason="DLQ_REPLAY")
                current = LedgerState.RECEIVED
            if current != target:
                if current.is_terminal:
                    logger.warning(
                        "Keeping terminal ledger state %s for %s (audit target %s)",
                        current.value,
                        outcome.call_id,
                        target.value,
                    )
                    outcome.state = current
                else:
                    ledger.transition(con, outcome.call_id, target, reason=ledger_reason)

        con.execute(
            "UPDATE dlq_items SET status = 'RECOVERED', next_retry_at = NULL "
            "WHERE call_id = ? AND status = 'PENDING'",
            (outcome.call_id,),
        )

    _run_in_tx(con, _op)


def _mark_failed(con: sqlite3.Connection, call_id: str, error: BaseException) -> None:
    reason = f"AUDIT_ERROR:{type(error).__name__}"
    try:
        state, _, _ = ledger.get_state(con, call_id)
        if not state.is_terminal:
            with con:
                ledger.transition(con, call_id, LedgerState.FAILED, reason=reason)
    except ledger.CallNotFoundError:
        pass
    except Exception:
        logger.exception("Could not mark %s FAILED in the ledger", call_id)
    try:
        resilience.push_dlq(con, call_id, error)
    except Exception:
        logger.exception("Could not push %s to the DLQ", call_id)


class _UnavailableLLMClient(LLMClient):
    model_id = "unavailable"

    async def complete(self, request: Any) -> Any:
        raise LLMError("no LLM client configured")


class ResilientLLMClient(LLMClient):
    """Retry + circuit-breaker wrapper around an LLM client."""

    def __init__(
        self,
        inner: LLMClient,
        *,
        breaker: Optional[resilience.CircuitBreaker] = None,
        max_retries: int = resilience.DEFAULT_MAX_RETRIES,
        base_delay_s: float = resilience.DEFAULT_BASE_DELAY_S,
        max_delay_s: float = resilience.DEFAULT_MAX_DELAY_S,
        rng: Any = None,
    ) -> None:
        self.inner = inner
        self.breaker = breaker
        self.max_retries = max(0, int(max_retries))
        self.base_delay_s = max(0.0, float(base_delay_s))
        self.max_delay_s = max(0.0, float(max_delay_s))
        self.rng = rng
        self.model_id = getattr(inner, "model_id", "resilient")

    async def complete(self, request: Any) -> Any:
        async def _attempt() -> Any:
            if self.breaker is not None:
                return await self.breaker.call(self.inner.complete, request)
            return await self.inner.complete(request)

        return await resilience.retry_async(
            _attempt,
            max_retries=self.max_retries,
            base=self.base_delay_s,
            cap=self.max_delay_s,
            non_retryable=(resilience.CircuitOpenError,),
            rng=self.rng,
        )

    async def close(self) -> None:
        close = getattr(self.inner, "close", None)
        if close is not None:
            await close()

    async def __aenter__(self) -> "ResilientLLMClient":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()


# ------------------------------------------------------------------ audit one call
async def audit_call(
    con: sqlite3.Connection,
    call: CallRecord | dict[str, Any] | str,
    policies: Optional[dict[str, Policy] | Iterable[Policy] | str | Path] = None,
    llm_client: Optional[LLMClient] = None,
    config: Optional[AuditConfig] = None,
    *,
    asr_report: Any = None,
    engine: Optional[RuleEngine] = None,
    breaker: Optional[resilience.CircuitBreaker] = None,
    raise_on_error: bool = False,
) -> AuditOutcome:
    """Audit one call atomically, containing any failure in the DLQ.

    The returned outcome has ``state=FAILED`` when the call could not be
    audited.  Set ``raise_on_error=True`` if the caller wants the exception.
    """
    started = time.perf_counter()
    cfg = config or AuditConfig()
    if isinstance(policies, LLMClient) and not isinstance(llm_client, LLMClient):
        policies, llm_client = llm_client, policies
    if isinstance(call, str):
        call_id = call
    elif isinstance(call, dict):
        call_id = str(call.get("call_id") or "unknown")
    else:
        call_id = getattr(call, "call_id", "unknown")
    report = asr_report

    try:
        policy_list = ensure_policies(con, policies)
        record = _coerce_call(con, call)
        call_id = record.call_id
        report = asr_report or analyze_call(record)
        client: LLMClient = llm_client or _UnavailableLLMClient()
        if llm_client is not None and (cfg.retry_enabled or breaker is not None):
            client = ResilientLLMClient(
                client,
                breaker=breaker,
                max_retries=cfg.max_retries,
                base_delay_s=cfg.base_delay_s,
                max_delay_s=cfg.max_delay_s,
            )

        result: FunnelResult = await run_funnel(
            record,
            policy_list,
            client,
            config=cfg.funnel_config(),
            asr_report=report,
            engine=engine,
        )
        if result.errors:
            raise AuditError("; ".join(result.errors))

        target = report.ledger_state
        review_reasons = _review_reasons(report, result.verdicts)
        outcome = AuditOutcome(
            call_id=call_id,
            state=target,
            audibility=str(getattr(report.audibility, "value", report.audibility)),
            coverage=float(report.coverage),
            verdicts=dict(result.verdicts),
            review_reasons=review_reasons,
            llm_calls=result.llm_calls,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )
        _persist_success(con, outcome, target, _ledger_reason(report), review_reasons)
        return outcome
    except Exception as exc:
        _mark_failed(con, call_id, exc)
        outcome = AuditOutcome(
            call_id=call_id,
            state=LedgerState.FAILED,
            audibility=str(getattr(getattr(report, "audibility", None), "value", "FAILED")),
            coverage=float(getattr(report, "coverage", 0.0) or 0.0),
            errors=(f"{type(exc).__name__}: {exc}",),
            duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )
        if raise_on_error:
            raise AuditError(outcome.errors[0]) from exc
        return outcome


process_call = audit_call
audit_one = audit_call


# ------------------------------------------------------------------ partial/streaming hook
def audit_partial_transcript(
    turns_so_far: Iterable[Turn | dict[str, Any]],
    metadata: Optional[dict[str, Any] | CallMetadata] = None,
    *,
    policies: Optional[dict[str, Policy] | Iterable[Policy] | str | Path] = None,
    window_turns: int = 3,
    include_call_level: bool = False,
    fast_check: bool = False,
) -> dict[str, Any]:
    """Score a partial transcript with layer-1 rules for a streaming hook.

    This is the active-blocking demonstration: a CLEAR_VIOLATION in any
    sliding window sets ``should_block`` so a real telephony integration could
    interrupt the call before the post-call audit runs.
    """
    md = metadata if isinstance(metadata, CallMetadata) else CallMetadata.model_validate(metadata or {})
    call_id = "partial"
    if isinstance(metadata, dict):
        call_id = str(metadata.get("call_id") or "partial")
    turns = [turn if isinstance(turn, Turn) else Turn.model_validate(turn) for turn in turns_so_far]
    record = CallRecord(call_id=call_id, metadata=md, turns=turns)
    report = analyze_call(record)

    loaded = _coerce_policies(policies)
    selected = [
        policy
        for policy in loaded
        if include_call_level or policy.type in (PolicyType.LOCAL, PolicyType.LOCAL.value)
    ]
    if fast_check:
        selected = [policy for policy in selected if policy.policy_id in FAST_POLICY_IDS]
    engine = RuleEngine({policy.policy_id: policy for policy in selected})

    def _evaluate(call_record: CallRecord) -> list[Any]:
        return engine.evaluate_all(call_record, asr_report=analyze_call(call_record))

    full_results = _evaluate(record)
    windows: list[dict[str, Any]] = []
    all_results = list(full_results)
    size = max(1, int(window_turns))
    for end in range(1, len(turns) + 1):
        start = max(0, end - size)
        window_record = record.model_copy(update={"turns": turns[start:end]})
        window_results = _evaluate(window_record)
        all_results.extend(window_results)
        windows.append(
            {
                "start_index": start,
                "end_index": end - 1,
                "decisions": {r.policy_id: r.decision.value for r in window_results},
                "violations": [r.policy_id for r in window_results if r.decision == RuleDecision.CLEAR_VIOLATION],
            }
        )

    worst: dict[str, Any] = {}
    for result in all_results:
        previous = worst.get(result.policy_id)
        if previous is None or _DECISION_RANK[result.decision] > _DECISION_RANK[previous.decision]:
            worst[result.policy_id] = result

    violations = [
        {
            "policy_id": result.policy_id,
            "decision": result.decision.value,
            "evidence": result.evidence,
            "evidence_turn": result.evidence_turn,
            "reason": result.reason,
        }
        for result in worst.values()
        if result.decision == RuleDecision.CLEAR_VIOLATION
    ]
    decisions = {pid: result.decision.value for pid, result in worst.items()}
    results_payload = {
        pid: {
            "decision": result.decision.value,
            "evidence": result.evidence,
            "evidence_turn": result.evidence_turn,
            "reason": result.reason,
        }
        for pid, result in worst.items()
    }
    return PartialAuditResult(
        {
            "call_id": call_id,
            "coverage": float(report.coverage),
            "audibility": str(getattr(report.audibility, "value", report.audibility)),
            "total_turns": len(turns),
            "window_turns": size,
            "decisions": decisions,
            "results": results_payload,
            "violations": violations,
            "should_block": bool(violations),
            "reason": violations[0]["reason"] if violations else None,
            "masked_turn_indices": list(getattr(report, "inaudible_turn_indices", ())),
            "review_reasons": [r.value for r in getattr(report, "review_reasons", ())],
        }
    )


score_partial_transcript = audit_partial_transcript
audit_partial = audit_partial_transcript
partial_audit = audit_partial_transcript


# ------------------------------------------------------------------ recovery / reconciliation
def _put_nowait(queue: Any, call_id: str) -> None:
    if queue is None:
        return
    put_nowait = getattr(queue, "put_nowait", None)
    if callable(put_nowait):
        put_nowait(call_id)
        return
    put = getattr(queue, "put", None)
    if callable(put):
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        loop.create_task(put(call_id))


def recover_unfinished(
    con: sqlite3.Connection,
    queue: Any = None,
    *,
    limit: Optional[int] = None,
) -> list[str]:
    """Re-enqueue calls that were left in a non-terminal ledger state."""
    rows = ledger.get_non_terminal_calls(con)
    call_ids = [row["call_id"] for row in rows[: max(0, int(limit)) if limit is not None else None]]
    for call_id in call_ids:
        _put_nowait(queue, call_id)
    if call_ids:
        logger.info("Recovered %d unfinished call(s)", len(call_ids))
    return call_ids


def reconcile_once(
    con: sqlite3.Connection,
    queue: Any = None,
    *,
    stuck_timeout_s: int = DEFAULT_STUCK_TIMEOUT_S,
    now: Optional[str] = None,
    require_all_terminal: bool = False,
    raise_on_error: bool = False,
) -> dict[str, Any]:
    """Run one reconciliation pass and re-enqueue stuck calls."""
    try:
        report = ledger.reconcile(
            con,
            stuck_timeout_s=stuck_timeout_s,
            now=now,
            require_all_terminal=require_all_terminal,
        )
    except ledger.ReconciliationError as exc:
        report = exc.report
        if raise_on_error:
            raise
        logger.warning("Reconciliation reported an error: %s", exc)
    for call_id in report.get("stuck_call_ids", ()):  # type: ignore[union-attr]
        _put_nowait(queue, call_id)
    return report


async def reconciliation_loop(
    con: sqlite3.Connection,
    queue: Any,
    *,
    interval_s: float = DEFAULT_RECONCILE_INTERVAL_S,
    stuck_timeout_s: int = DEFAULT_STUCK_TIMEOUT_S,
    stop_event: Optional[asyncio.Event] = None,
) -> None:
    """Periodic reconciliation loop (the pool also runs one at startup)."""
    delay = max(0.01, float(interval_s))
    while True:
        try:
            reconcile_once(con, queue, stuck_timeout_s=stuck_timeout_s)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Reconciliation pass failed")
        if stop_event is not None:
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=delay)
                return
            except asyncio.TimeoutError:
                continue
        await asyncio.sleep(delay)


async def dlq_replayer_loop(
    con: sqlite3.Connection,
    queue: Any,
    *,
    interval_s: float = DEFAULT_DLQ_REPLAY_INTERVAL_S,
    breaker: Any = None,
    max_replays: int = 3,
    max_age_hours: float = 24.0,
    stop_event: Optional[asyncio.Event] = None,
) -> None:
    """Background DLQ escalation + replay loop."""
    delay = max(0.01, float(interval_s))
    while True:
        try:
            resilience.escalate_aged_dlq(
                con, max_replays=max_replays, max_age_hours=max_age_hours
            )
            resilience.replay_dlq(con, queue, breaker=breaker)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("DLQ replay pass failed")
        if stop_event is not None:
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=delay)
                return
            except asyncio.TimeoutError:
                continue
        await asyncio.sleep(delay)


# ------------------------------------------------------------------ worker pool
class AuditWorkerPool:
    """Async worker pool with per-call containment and periodic maintenance."""

    def __init__(
        self,
        con: sqlite3.Connection | str,
        policies: Optional[dict[str, Policy] | Iterable[Policy] | str | Path] = None,
        llm_client: Optional[LLMClient] = None,
        config: Optional[AuditConfig] = None,
        *,
        queue: Optional[asyncio.Queue] = None,
        breaker: Optional[resilience.CircuitBreaker] = None,
        **config_overrides: Any,
    ) -> None:
        if isinstance(con, str):
            self.con = db.connect(con)
            db.init_schema(self.con)
            self._owns_con = True
        else:
            self.con = con
            self._owns_con = False
        # Accept the common (con, client, policies) positional order too.
        if isinstance(policies, LLMClient) and not isinstance(llm_client, LLMClient):
            policies, llm_client = llm_client, policies
        if config is None:
            allowed = {k: v for k, v in config_overrides.items() if hasattr(AuditConfig, k)}
            config = AuditConfig(**allowed)
        self.config = config
        self.policies = ensure_policies(self.con, policies)
        self.llm_client = llm_client
        self.queue = queue or asyncio.Queue(maxsize=self.config.queue_maxsize)
        self.breaker = breaker or resilience.CircuitBreaker(
            failure_threshold=self.config.failure_threshold,
            recovery_timeout=self.config.recovery_timeout_s,
        )
        self.outcomes: dict[str, AuditOutcome] = {}
        self.processed = 0
        self.failed = 0
        self._workers: list[asyncio.Task] = []
        self._loops: list[asyncio.Task] = []
        self._started = False
        self._stopping = False

    async def start(self, *, recover: bool = True) -> "AuditWorkerPool":
        if self._started:
            return self
        self._started = True
        self._stopping = False
        if recover:
            self.recover_unfinished()
        self._workers = [
            asyncio.create_task(self._worker(index), name=f"audit-worker-{index}")
            for index in range(self.config.worker_count)
        ]
        if self.config.enable_reconcile_loop:
            self.reconcile()
            self._loops.append(asyncio.create_task(self._reconcile_loop(), name="audit-reconcile"))
        if self.config.enable_dlq_replay_loop:
            self._loops.append(asyncio.create_task(self._dlq_loop(), name="audit-dlq-replay"))
        return self

    async def stop(self) -> None:
        if not self._started:
            return
        self._stopping = True
        for _ in self._workers:
            await self.queue.put(None)
        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)
        for task in self._loops:
            task.cancel()
        if self._loops:
            await asyncio.gather(*self._loops, return_exceptions=True)
        self._workers = []
        self._loops = []
        self._started = False
        if self._owns_con:
            self.con.close()

    close = stop

    async def submit(self, call_id: str) -> None:
        await self.queue.put(call_id)

    put = submit

    async def join(self) -> None:
        await self.queue.join()

    def recover_unfinished(self, *, limit: Optional[int] = None) -> list[str]:
        return recover_unfinished(self.con, self.queue, limit=limit)

    def reconcile(self) -> dict[str, Any]:
        return reconcile_once(
            self.con,
            self.queue,
            stuck_timeout_s=self.config.stuck_timeout_s,
        )

    def replay_dlq(self, *, max_items: Optional[int] = None) -> int:
        resilience.escalate_aged_dlq(
            self.con,
            max_replays=self.config.dlq_max_replays,
            max_age_hours=self.config.dlq_max_age_hours,
        )
        return resilience.replay_dlq(
            self.con,
            self.queue,
            breaker=self.breaker,
            max_items=max_items,
        )

    async def audit_one(self, call_id: str) -> AuditOutcome:
        return await audit_call(
            self.con,
            call_id,
            self.policies,
            self.llm_client,
            self.config,
            breaker=self.breaker,
        )

    async def run_batch(
        self,
        call_ids: Iterable[str] | str,
        *,
        reconcile_at_end: bool = True,
        stop_after: bool = True,
        timeout: Optional[float] = None,
        recover: bool = False,
    ) -> list[AuditOutcome]:
        """Process a finite batch and wait until every queue item is done."""
        if isinstance(call_ids, str):
            call_ids = [call_ids]
        ids = list(call_ids)
        started_here = not self._started
        if started_here:
            await self.start(recover=recover)
        for call_id in ids:
            await self.queue.put(call_id)
        join = self.queue.join()
        if timeout is not None:
            await asyncio.wait_for(join, timeout=timeout)
        else:
            await join
        if reconcile_at_end:
            self.reconcile()
        if stop_after and started_here:
            await self.stop()
        return [self.outcomes[call_id] for call_id in ids if call_id in self.outcomes]

    run = run_batch
    process_batch = run_batch

    async def _worker(self, index: int) -> None:
        while True:
            call_id = await self.queue.get()
            if call_id is None:
                self.queue.task_done()
                return
            try:
                outcome = await audit_call(
                    self.con,
                    call_id,
                    self.policies,
                    self.llm_client,
                    self.config,
                    breaker=self.breaker,
                )
                self.outcomes[call_id] = outcome
                self.processed += 1
                if outcome.state == LedgerState.FAILED:
                    self.failed += 1
            except asyncio.CancelledError:
                raise
            except Exception:
                self.failed += 1
                logger.exception("Worker %d failed on call %s", index, call_id)
            finally:
                self.queue.task_done()

    async def _reconcile_loop(self) -> None:
        while not self._stopping:
            await asyncio.sleep(self.config.reconcile_interval_s)
            try:
                self.reconcile()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Periodic reconciliation failed")

    async def _dlq_loop(self) -> None:
        while not self._stopping:
            try:
                self.replay_dlq()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Periodic DLQ replay failed")
            await asyncio.sleep(self.config.dlq_replay_interval_s)

    async def __aenter__(self) -> "AuditWorkerPool":
        return await self.start()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.stop()


# Compatibility aliases used by service/CLI code.
AuditService = AuditWorkerPool
WorkerPool = AuditWorkerPool
AuditWorker = AuditWorkerPool
AuditPipeline = AuditWorkerPool
WorkerPoolConfig = AuditConfig
run_audit = audit_call
audit = audit_call
recover = recover_unfinished


async def run_audit_batch(
    con: sqlite3.Connection | str,
    call_ids: Iterable[str] | str,
    policies: Optional[dict[str, Policy] | Iterable[Policy] | str | Path] = None,
    llm_client: Optional[LLMClient] = None,
    config: Optional[AuditConfig] = None,
    **kwargs: Any,
) -> list[AuditOutcome]:
    """Convenience wrapper around :class:`AuditWorkerPool.run_batch`."""
    pool = AuditWorkerPool(con, policies, llm_client, config)
    return await pool.run_batch(call_ids, **kwargs)


run_batch = run_audit_batch
process_batch = run_audit_batch
