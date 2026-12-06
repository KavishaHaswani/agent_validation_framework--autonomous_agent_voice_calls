"""LLM failure injection: rates, retries, breaker opening, DLQ, and replay recovery."""
from __future__ import annotations

import asyncio

import pytest

from auditor import db, ledger, resilience
from auditor.audit import AuditConfig, AuditWorkerPool, audit_call, run_audit_batch
from auditor.ingest import ingest_call
from auditor.llm_client import (
    HeuristicMockLLMClient,
    LLMClient,
    LLMError,
    LLMResult,
    PolicyVerdict,
    StubLoadTestLLMClient,
)
from auditor.models import LedgerState, VerdictValue


def con():
    c = db.connect(":memory:")
    db.init_schema(c)
    return c


def turn(text, speaker="agent", start=0.0, end=5.0):
    return {
        "speaker": speaker,
        "text": text,
        "start": start,
        "end": end,
        "asr_conf": 0.95,
        "lang": "en",
        "lang_prob": 0.99,
        "no_speech_prob": 0.01,
        "compression_ratio": 1.5,
    }


def record(call_id):
    return {
        "call_id": call_id,
        "metadata": {"started_at": "2026-11-10T10:00:00", "language": "en", "lender": "Acme"},
        "turns": [
            turn("Hello, this is an automated assistant from Acme."),
            turn("Please pay the instalment of rupees 4000 today.", start=5, end=10),
            turn("Okay, I will pay.", speaker="borrower", start=10, end=12),
        ],
    }


def config(**overrides):
    values = dict(
        worker_count=10,
        max_retries=0,
        base_delay_s=0.0,
        max_delay_s=0.0,
        clear_pass_sample_rate=1.0,
        enable_reconcile_loop=False,
        enable_dlq_replay_loop=False,
        failure_threshold=1000,
    )
    values.update(overrides)
    return AuditConfig(**values)


def ingest_many(c, n=30):
    ids = [f"fail-{i:03d}" for i in range(n)]
    for call_id in ids:
        ingest_call(c, record(call_id))
    return ids


@pytest.mark.parametrize(
    "rate",
    [0.0, 0.05, 0.30, 1.0],
)
def test_failure_injection_rates_keep_ledger_terminal_and_dlq_populated(rate):
    c = con()
    ids = ingest_many(c)
    client = StubLoadTestLLMClient(
        latency_mode="fixed",
        mean_latency_s=0.0,
        time_scale=0.0,
        timeout_rate=0.0,
        rate_limit_rate=0.0,
        failure_rate=rate,
        seed=42,
    )
    outcomes = asyncio.run(run_audit_batch(c, ids, llm_client=client, config=config()))
    failed = sum(1 for outcome in outcomes if outcome.state == LedgerState.FAILED)
    assert len(outcomes) == 30
    assert all(outcome.state.is_terminal for outcome in outcomes)
    dlq = c.execute("SELECT COUNT(*) FROM dlq_items").fetchone()[0]
    assert dlq == failed

    if rate == 0.0:
        assert failed == 0
    elif rate == 1.0:
        assert failed == 30
    else:
        assert 0 < failed < 30

    report = ledger.reconcile(c, require_all_terminal=True)
    assert report["reconciled"] is True
    assert report["non_terminal_count"] == 0


class FlakyClient(LLMClient):
    model_id = "flaky"

    def __init__(self):
        self.attempts = 0

    async def complete(self, request):
        self.attempts += 1
        if self.attempts == 1:
            raise LLMError("transient provider error")
        return LLMResult(
            verdicts=[
                PolicyVerdict(policy_id=policy_id, verdict=VerdictValue.PASS)
                for policy_id in request.policy_ids
            ],
            model=self.model_id,
        )


def test_retry_recovers_a_transient_llm_failure():
    c = con()
    ingest_call(c, record("flaky"))
    client = FlakyClient()
    outcome = asyncio.run(
        audit_call(
            c,
            "flaky",
            llm_client=client,
            config=config(max_retries=2, retry_enabled=True, failure_threshold=1000),
        )
    )
    assert outcome.state == LedgerState.AUDITED
    assert client.attempts >= 2
    assert c.execute("SELECT state FROM ledger WHERE call_id='flaky'").fetchone()[0] == "AUDITED"


def test_sustained_failure_opens_breaker_and_fills_dlq():
    c = con()
    ids = ingest_many(c, 5)
    client = StubLoadTestLLMClient(
        latency_mode="fixed",
        mean_latency_s=0.0,
        time_scale=0.0,
        timeout_rate=0.0,
        rate_limit_rate=0.0,
        failure_rate=1.0,
        seed=42,
    )

    async def scenario():
        pool = AuditWorkerPool(
            c,
            llm_client=client,
            config=config(failure_threshold=1, max_retries=0),
        )
        outcomes = await pool.run_batch(ids)
        breaker_state = pool.breaker.state
        await pool.stop()
        return outcomes, breaker_state

    outcomes, breaker_state = asyncio.run(scenario())
    assert all(outcome.state == LedgerState.FAILED for outcome in outcomes)
    assert breaker_state == resilience.CircuitState.OPEN
    assert c.execute("SELECT COUNT(*) FROM dlq_items WHERE status='PENDING'").fetchone()[0] == 5
    assert ledger.reconcile(c, require_all_terminal=True)["reconciled"] is True


def test_replay_dlq_recovers_failed_calls_without_double_auditing():
    c = con()
    ids = ingest_many(c, 5)
    failing = StubLoadTestLLMClient(
        latency_mode="fixed",
        mean_latency_s=0.0,
        time_scale=0.0,
        failure_rate=1.0,
        seed=42,
    )
    asyncio.run(run_audit_batch(c, ids, llm_client=failing, config=config(failure_threshold=1000)))
    assert c.execute("SELECT COUNT(*) FROM dlq_items WHERE status='PENDING'").fetchone()[0] == 5

    queue: asyncio.Queue = asyncio.Queue()
    replayed = resilience.replay_dlq(c, queue, breaker=resilience.CircuitBreaker())
    assert replayed == 5
    replay_ids = [queue.get_nowait() for _ in range(queue.qsize())]
    assert set(replay_ids) == set(ids)
    assert c.execute("SELECT COUNT(*) FROM ledger WHERE state='RECEIVED'").fetchone()[0] == 5

    recovered = asyncio.run(
        run_audit_batch(c, replay_ids, llm_client=HeuristicMockLLMClient(), config=config())
    )
    assert all(outcome.state == LedgerState.AUDITED for outcome in recovered)
    assert c.execute("SELECT COUNT(*) FROM dlq_items WHERE status='RECOVERED'").fetchone()[0] == 5
    duplicates = c.execute(
        "SELECT call_id, policy_id, policy_version, COUNT(*) FROM verdicts "
        "GROUP BY call_id, policy_id, policy_version HAVING COUNT(*) > 1"
    ).fetchall()
    assert duplicates == []
    assert ledger.reconcile(c, require_all_terminal=True)["reconciled"] is True
