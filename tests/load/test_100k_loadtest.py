"""100,000-call async load test using the same command as `make loadtest`."""
from __future__ import annotations

import asyncio

from auditor.loadtest import run_load_test


def test_100k_stubbed_requests_expose_throughput_and_percentiles():
    result = asyncio.run(
        run_load_test(
            n=100_000,
            concurrency=1_000,
            mean_latency_s=0.0,
            time_scale=0.0,
            timeout_rate=0.05,
            rate_limit_rate=0.05,
            latency_mode="fixed",
            seed=42,
        )
    )
    assert result.n == 100_000
    assert result.ok + result.errors == 100_000
    assert 0.09 <= result.error_rate <= 0.11
    assert result.throughput_per_s > 0
    assert 0.0 <= result.p50_ms <= result.p95_ms <= result.p99_ms
    assert result.pipeline_calls > 0
    assert result.ledger_total == result.pipeline_calls
    assert result.ledger_terminal == result.ledger_total
    assert result.reconciled is True
    assert result.dlq_size == result.dlq_replayed
    assert result.dlq_recovered == result.dlq_size
