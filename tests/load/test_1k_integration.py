"""1,000-call integration load test with stubbed latency and injected failures."""
from __future__ import annotations

import asyncio

from auditor import db, ledger
from auditor.audit import AuditConfig, run_audit_batch
from auditor.ingest import ingest_call
from auditor.llm_client import StubLoadTestLLMClient
from synth.inject import generate_calls


def test_1000_call_pipeline_reaches_terminal_ledger_and_reconciles():
    c = db.connect(":memory:")
    db.init_schema(c)
    calls = generate_calls(1_000, seed=42)
    for call in calls:
        ingest_call(c, call)

    client = StubLoadTestLLMClient(
        latency_mode="fixed",
        mean_latency_s=0.002,
        time_scale=0.1,
        timeout_rate=0.05,
        rate_limit_rate=0.05,
        seed=42,
    )
    config = AuditConfig(
        worker_count=50,
        max_retries=0,
        base_delay_s=0.0,
        max_delay_s=0.0,
        clear_pass_sample_rate=0.25,
        enable_reconcile_loop=False,
        enable_dlq_replay_loop=False,
    )
    outcomes = asyncio.run(
        run_audit_batch(c, [call["call_id"] for call in calls], llm_client=client, config=config)
    )

    assert len(outcomes) == 1_000
    assert all(outcome.state.is_terminal for outcome in outcomes)
    assert c.execute("SELECT COUNT(*) FROM calls").fetchone()[0] == 1_000
    assert c.execute("SELECT COUNT(*) FROM ledger WHERE state IN ('RECEIVED','TRANSCRIBED')").fetchone()[0] == 0
    assert c.execute("SELECT COUNT(*) FROM dlq_items").fetchone()[0] > 0
    report = ledger.reconcile(c, require_all_terminal=True)
    assert report["reconciled"] is True
    assert report["unaccounted_count"] == 0
