"""Retry/backoff limits, circuit-breaker state machine, and DLQ aging."""
from __future__ import annotations

import asyncio
import random

import pytest

from auditor import db, resilience


def con():
    c = db.connect(":memory:")
    db.init_schema(c)
    return c


def test_backoff_defaults_cap_and_max_retries():
    policy = resilience.BackoffPolicy()
    assert policy.base == 1.0
    assert policy.cap == 30.0
    assert policy.max_retries == 5
    assert len(policy.delays()) == 5

    capped = resilience.BackoffPolicy(base=10.0, cap=30.0, rng=random.Random(1))
    for index in range(12):
        assert capped.ceiling(index) <= 30.0
        assert 0.0 <= capped.delay(index) <= 30.0


def test_retry_attempt_count_is_max_retries_plus_one():
    attempts = {"n": 0}
    sleeps: list[float] = []

    async def always_fail():
        attempts["n"] += 1
        raise ValueError("transient")

    async def fake_sleep(delay):
        sleeps.append(delay)

    async def run():
        with pytest.raises(ValueError):
            await resilience.retry_async(
                always_fail,
                max_retries=5,
                base=0.01,
                cap=30.0,
                sleep=fake_sleep,
                rng=random.Random(7),
            )

    asyncio.run(run())
    assert attempts["n"] == 6
    assert len(sleeps) == 5
    assert all(0.0 <= delay <= 30.0 for delay in sleeps)


def test_non_retryable_exception_is_not_retried():
    attempts = {"n": 0}

    async def circuit_open():
        attempts["n"] += 1
        raise resilience.CircuitOpenError("open")

    async def run():
        with pytest.raises(resilience.CircuitOpenError):
            await resilience.retry_async(
                circuit_open,
                max_retries=5,
                base=0.0,
                non_retryable=(resilience.CircuitOpenError,),
                sleep=lambda _: asyncio.sleep(0),
            )

    asyncio.run(run())
    assert attempts["n"] == 1


def test_circuit_breaker_closed_open_half_open_closed():
    clock = {"now": 0.0}
    breaker = resilience.CircuitBreaker(
        failure_threshold=3,
        recovery_timeout=30.0,
        clock=lambda: clock["now"],
    )

    async def fail():
        raise ValueError("boom")

    async def ok():
        return "ok"

    async def scenario():
        assert breaker.state == resilience.CircuitState.CLOSED
        for _ in range(3):
            with pytest.raises(ValueError):
                await breaker.call(fail)
        assert breaker.state == resilience.CircuitState.OPEN
        with pytest.raises(resilience.CircuitOpenError):
            await breaker.call(ok)

        clock["now"] = 30.0
        assert breaker.state == resilience.CircuitState.HALF_OPEN
        assert await breaker.call(ok) == "ok"
        assert breaker.state == resilience.CircuitState.CLOSED
        assert breaker.failure_count == 0

    asyncio.run(scenario())


def test_half_open_probe_failure_reopens_circuit():
    clock = {"now": 0.0}
    breaker = resilience.CircuitBreaker(failure_threshold=1, recovery_timeout=5.0, clock=lambda: clock["now"])

    async def fail():
        raise ValueError("boom")

    async def scenario():
        with pytest.raises(ValueError):
            await breaker.call(fail)
        assert breaker.is_open
        clock["now"] = 5.0
        assert breaker.is_half_open
        with pytest.raises(ValueError):
            await breaker.call(fail)
        assert breaker.is_open

    asyncio.run(scenario())


def test_dlq_aging_boundary_replay_count_and_review_item():
    c = con()
    resilience.push_dlq(c, "old", "provider timeout", now="2026-11-01T00:00:00")

    assert resilience.escalate_aged_dlq(c, max_replays=99, max_age_hours=24, now="2026-11-01T23:59:59") == 0
    assert resilience.get_dlq_items(c)[0]["status"] == "PENDING"

    assert resilience.escalate_aged_dlq(c, max_replays=99, max_age_hours=24, now="2026-11-02T00:00:00") == 1
    row = resilience.get_dlq_items(c)[0]
    assert row["status"] == "AGED_REVIEW"
    assert row["attempt_count"] == 1
    review = c.execute("SELECT call_id, reason, status FROM review_items").fetchall()
    assert review == [("old", "DLQ_AGED", "OPEN")]
    assert c.execute("SELECT COUNT(*) FROM dlq_items").fetchone()[0] == 1


def test_dlq_replay_respects_breaker_and_next_retry():
    c = con()
    c.execute("INSERT INTO calls (call_id, started_at, source) VALUES ('c1','2026-11-01T00:00:00','synthetic')")
    c.execute("INSERT INTO ledger (call_id, state, reason, updated_at) VALUES ('c1','FAILED','LLM_TIMEOUT','2026-11-01T00:00:00')")
    c.commit()
    resilience.push_dlq(c, "c1", "boom", now="2026-11-01T00:00:00", next_retry_at="2026-11-01T01:00:00")
    queue: asyncio.Queue = asyncio.Queue()

    open_breaker = resilience.CircuitBreaker(failure_threshold=1)
    open_breaker.record_failure()
    assert resilience.replay_dlq(c, queue, breaker=open_breaker, now="2026-11-01T02:00:00") == 0
    assert queue.qsize() == 0

    closed = resilience.CircuitBreaker()
    assert resilience.replay_dlq(c, queue, breaker=closed, now="2026-11-01T00:30:00") == 0
    assert resilience.replay_dlq(c, queue, breaker=closed, now="2026-11-01T02:00:00") == 1
    assert queue.get_nowait() == "c1"
    assert resilience.get_dlq_items(c)[0]["replay_count"] == 1
    assert c.execute("SELECT state FROM ledger WHERE call_id='c1'").fetchone()[0] == "RECEIVED"


def test_mark_dlq_recovered_retains_row_and_sets_status():
    c = con()
    resilience.push_dlq(c, "c1", "boom")
    assert resilience.mark_dlq_recovered(c, "c1") == 1
    assert resilience.get_dlq_items(c)[0]["status"] == "RECOVERED"
    assert c.execute("SELECT COUNT(*) FROM dlq_items").fetchone()[0] == 1
