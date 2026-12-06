"""Unit tests for retry, circuit-breaker, and DLQ behavior."""
from __future__ import annotations

import asyncio
import random

import pytest

from auditor import db, resilience


def _con():
    con = db.connect(":memory:")
    db.init_schema(con)
    return con


def test_full_jitter_backoff_bounds_and_cap():
    policy = resilience.BackoffPolicy(base=1.0, cap=30.0, rng=random.Random(7))
    delays = policy.delays(7)
    assert len(delays) == 7
    for index, delay in enumerate(delays):
        assert 0.0 <= delay <= min(30.0, 1.0 * (2**index))


def test_retry_async_succeeds_then_exhausts():
    attempts = {"n": 0}
    sleeps: list[float] = []

    async def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise ValueError("transient")
        return "ok"

    async def fake_sleep(delay):
        sleeps.append(delay)

    async def run_success():
        return await resilience.retry_async(
            flaky,
            max_retries=5,
            base=0.01,
            cap=0.02,
            sleep=fake_sleep,
            rng=random.Random(1),
        )

    result = asyncio.run(run_success())
    assert result == "ok"
    assert attempts["n"] == 3
    assert len(sleeps) == 2
    assert all(0.0 <= delay <= 0.02 for delay in sleeps)

    attempts["n"] = 0

    async def always_fail():
        attempts["n"] += 1
        raise ValueError("still broken")

    async def run_failure():
        with pytest.raises(ValueError):
            await resilience.retry_async(
                always_fail,
                max_retries=2,
                base=0.0,
                cap=0.0,
                sleep=fake_sleep,
            )

    asyncio.run(run_failure())
    assert attempts["n"] == 3


def test_circuit_breaker_open_half_open_closed():
    clock = {"now": 0.0}
    breaker = resilience.CircuitBreaker(
        failure_threshold=2,
        recovery_timeout=10.0,
        clock=lambda: clock["now"],
    )

    async def fail():
        raise ValueError("boom")

    async def succeed():
        return "ok"

    async def scenario():
        for _ in range(2):
            with pytest.raises(ValueError):
                await breaker.call(fail)

        assert breaker.state == resilience.CircuitState.OPEN
        with pytest.raises(resilience.CircuitOpenError):
            await breaker.call(succeed)

        clock["now"] = 10.1
        assert breaker.state == resilience.CircuitState.HALF_OPEN
        assert await breaker.call(succeed) == "ok"
        assert breaker.state == resilience.CircuitState.CLOSED

    asyncio.run(scenario())


def test_circuit_breaker_half_open_probe_failure_reopens():
    clock = {"now": 0.0}
    breaker = resilience.CircuitBreaker(
        failure_threshold=1,
        recovery_timeout=5.0,
        clock=lambda: clock["now"],
    )

    async def fail():
        raise ValueError("boom")

    async def scenario():
        with pytest.raises(ValueError):
            await breaker.call(fail)
        assert breaker.is_open

        clock["now"] = 6.0
        assert breaker.is_half_open
        with pytest.raises(ValueError):
            await breaker.call(fail)
        assert breaker.is_open

    asyncio.run(scenario())


def test_dlq_push_stats_alert_and_replay():
    con = _con()
    alerts: list[dict] = []
    first = resilience.push_dlq(con, "c1", "timeout")
    assert first["attempt_count"] == 1
    second = resilience.push_dlq(con, "c1", "timeout again")
    assert second["attempt_count"] == 2
    assert second["first_failed_at"] == first["first_failed_at"]

    stats = resilience.get_dlq_stats(con, alert_threshold=1, alert_hook=alerts.append)
    assert stats["pending_count"] == 1
    assert stats["max_attempt_count"] == 2
    assert stats["alert"] is True
    assert alerts and alerts[0]["pending"] == 1

    queue: asyncio.Queue = asyncio.Queue()
    open_breaker = resilience.CircuitBreaker(failure_threshold=1)
    open_breaker.record_failure()
    assert resilience.replay_dlq(con, queue, breaker=open_breaker) == 0
    assert queue.qsize() == 0

    closed_breaker = resilience.CircuitBreaker()
    assert resilience.replay_dlq(con, queue, breaker=closed_breaker) == 1
    assert queue.get_nowait() == "c1"
    row = resilience.get_dlq_items(con)[0]
    assert row["replay_count"] == 1
    assert row["status"] == "PENDING"


def test_escalate_aged_dlq_keeps_record_and_adds_review_item():
    con = _con()
    resilience.push_dlq(con, "c_old", "boom", now="2026-11-01T00:00:00")
    queue: asyncio.Queue = asyncio.Queue()
    assert resilience.replay_dlq(con, queue, now="2026-11-01T00:01:00") == 1

    escalated = resilience.escalate_aged_dlq(
        con,
        max_replays=1,
        max_age_hours=24,
        now="2026-11-01T00:02:00",
    )
    assert escalated == 1
    row = resilience.get_dlq_items(con)[0]
    assert row["status"] == "AGED_REVIEW"
    assert row["call_id"] == "c_old"
    reviews = con.execute("SELECT call_id, reason FROM review_items").fetchall()
    assert reviews == [("c_old", "DLQ_AGED")]
    assert con.execute("SELECT COUNT(*) FROM dlq_items").fetchone()[0] == 1


def test_escalate_aged_dlq_by_age():
    con = _con()
    resilience.push_dlq(con, "c_age", "boom", now="2026-11-01T00:00:00")
    assert (
        resilience.escalate_aged_dlq(
            con,
            max_replays=99,
            max_age_hours=24,
            now="2026-11-02T01:00:00",
        )
        == 1
    )
    assert resilience.get_dlq_items(con)[0]["status"] == "AGED_REVIEW"


def test_mark_dlq_recovered_retains_row():
    con = _con()
    resilience.push_dlq(con, "c1", "boom")
    assert resilience.mark_dlq_recovered(con, "c1") == 1
    row = resilience.get_dlq_items(con)[0]
    assert row["status"] == "RECOVERED"
    assert con.execute("SELECT COUNT(*) FROM dlq_items").fetchone()[0] == 1
