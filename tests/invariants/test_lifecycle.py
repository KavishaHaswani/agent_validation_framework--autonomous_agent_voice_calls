"""Lifecycle invariants: terminal accounting, redelivery, determinism, and recovery."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from auditor import db, ledger
from auditor.audit import AuditConfig, AuditWorkerPool, run_audit_batch
from auditor.ingest import ingest_call
from auditor.llm_client import HeuristicMockLLMClient, LLMClient, LLMResult, PolicyVerdict
from auditor.models import LedgerState, VerdictValue

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "data" / "sample"


def con():
    c = db.connect(":memory:")
    db.init_schema(c)
    return c


def records(name):
    return [json.loads(line) for line in (SAMPLE / f"{name}.jsonl").read_text().splitlines() if line.strip()]


def sample_records():
    return records("dev") + records("test") + records("edge_inputs")


def config(**overrides):
    values = dict(
        worker_count=20,
        max_retries=0,
        clear_pass_sample_rate=0.0,
        enable_reconcile_loop=False,
        enable_dlq_replay_loop=False,
    )
    values.update(overrides)
    return AuditConfig(**values)


def audit_non_terminal(c, client=None):
    ids = [row["call_id"] for row in ledger.get_non_terminal_calls(c)]
    if not ids:
        return []
    return asyncio.run(
        run_audit_batch(c, ids, llm_client=client or HeuristicMockLLMClient(), config=config())
    )


def turn(text, speaker="agent", start=0.0, end=5.0, **overrides):
    payload = dict(
        speaker=speaker,
        text=text,
        start=start,
        end=end,
        asr_conf=0.95,
        lang="en",
        lang_prob=0.99,
        no_speech_prob=0.01,
        compression_ratio=1.5,
    )
    payload.update(overrides)
    return payload


def record(call_id, turns):
    return {
        "call_id": call_id,
        "metadata": {"started_at": "2026-11-10T10:00:00", "language": "en", "lender": "Acme"},
        "turns": turns,
    }


class PassOnlyLLM(LLMClient):
    model_id = "pass-only"

    def __init__(self):
        self.call_ids: list[str] = []

    async def complete(self, request):
        self.call_ids.append(request.call_id)
        return LLMResult(
            verdicts=[
                PolicyVerdict(policy_id=policy_id, verdict=VerdictValue.PASS)
                for policy_id in request.policy_ids
            ],
            model=self.model_id,
        )


def test_every_ingested_sample_call_reaches_terminal_state_and_reconciles():
    c = con()
    for rec in sample_records():
        ingest_call(c, rec)
    assert c.execute("SELECT COUNT(*) FROM calls").fetchone()[0] == 131

    outcomes = audit_non_terminal(c)
    assert len(outcomes) == 124
    assert all(outcome.state.is_terminal for outcome in outcomes)
    states = {row[0] for row in c.execute("SELECT state FROM ledger")}
    assert states <= {state.value for state in LedgerState if state.is_terminal}
    report = ledger.reconcile(c, require_all_terminal=True)
    assert report["reconciled"] is True
    assert report["non_terminal_count"] == 0
    assert report["unaccounted_count"] == 0


def test_redelivery_is_idempotent_and_one_verdict_per_policy_version():
    c = con()
    by_id = {}
    for name in ("dev", "test", "edge_inputs"):
        for rec in records(name):
            by_id[rec["call_id"]] = rec
            ingest_call(c, rec)
    call_count = c.execute("SELECT COUNT(*) FROM calls").fetchone()[0]
    transcript_count = c.execute("SELECT COUNT(*) FROM transcripts").fetchone()[0]

    redeliveries = json.loads((SAMPLE / "redeliveries.json").read_text())
    for ids in redeliveries.values():
        for call_id in ids:
            result = ingest_call(c, by_id[call_id])
            assert result.status == "redelivery"
            assert result.ledger_state.is_terminal or result.ledger_state == LedgerState.RECEIVED

    assert c.execute("SELECT COUNT(*) FROM calls").fetchone()[0] == call_count
    assert c.execute("SELECT COUNT(*) FROM transcripts").fetchone()[0] == transcript_count

    audit_non_terminal(c)
    duplicates = c.execute(
        "SELECT call_id, policy_id, policy_version, COUNT(*) "
        "FROM verdicts GROUP BY call_id, policy_id, policy_version HAVING COUNT(*) > 1"
    ).fetchall()
    assert duplicates == []


def test_determinism_identical_input_and_rules_produce_identical_verdicts():
    recs = records("dev")[:12]
    snapshots = []
    for _ in range(2):
        c = con()
        for rec in recs:
            ingest_call(c, rec)
        audit_non_terminal(c)
        rows = c.execute(
            "SELECT call_id, policy_id, policy_version, model, verdict, evidence "
            "FROM verdicts ORDER BY call_id, policy_id, policy_version"
        ).fetchall()
        snapshots.append(rows)
    assert snapshots[0] == snapshots[1]
    assert snapshots[0]


def test_unauditable_call_is_never_marked_pass():
    c = con()
    ingest_call(
        c,
        record(
            "garbled",
            [
                turn(
                    "[inaudible] ... [crosstalk]",
                    asr_conf=0.1,
                    lang_prob=0.1,
                    no_speech_prob=0.95,
                    compression_ratio=0.5,
                )
            ],
        ),
    )
    client = PassOnlyLLM()
    outcome = asyncio.run(run_audit_batch(c, ["garbled"], llm_client=client, config=config()))
    assert outcome[0].state == LedgerState.UNAUDITABLE
    assert client.call_ids == []
    verdicts = [row[0] for row in c.execute("SELECT verdict FROM verdicts WHERE call_id='garbled'")]
    assert verdicts and set(verdicts) == {VerdictValue.UNINTELLIGIBLE.value}


def test_llm_cannot_override_layer_one_clear_violation():
    c = con()
    ingest_call(
        c,
        record(
            "threat",
            [
                turn("Hello, this is an automated assistant from Acme."),
                turn("If you do not pay tonight, we will send people to your house and tell your neighbours.", start=5, end=10),
            ],
        ),
    )
    client = PassOnlyLLM()
    outcome = asyncio.run(
        run_audit_batch(
            c,
            ["threat"],
            llm_client=client,
            config=config(clear_pass_sample_rate=1.0),
        )
    )[0]
    assert outcome.state == LedgerState.AUDITED
    verdict = c.execute(
        "SELECT verdict FROM verdicts WHERE call_id='threat' AND policy_id='no_threats'"
    ).fetchone()[0]
    assert verdict == VerdictValue.VIOLATION.value


def test_mid_batch_restart_recovers_only_non_terminal_calls():
    c = con()
    for call_id in ("done", "pending_a", "pending_b"):
        ingest_call(
            c,
            record(
                call_id,
                [
                    turn("Hello, this is an automated assistant from Acme."),
                    turn("If you do not pay, we will visit your house.", start=5, end=10),
                ],
            ),
        )
    asyncio.run(run_audit_batch(c, ["done"], llm_client=HeuristicMockLLMClient(), config=config()))
    done_verdicts = c.execute("SELECT COUNT(*) FROM verdicts WHERE call_id='done'").fetchone()[0]
    assert c.execute("SELECT state FROM ledger WHERE call_id='done'").fetchone()[0] == "AUDITED"

    client = PassOnlyLLM()

    async def restart():
        pool = AuditWorkerPool(
            c,
            llm_client=client,
            config=config(clear_pass_sample_rate=1.0),
        )
        await pool.start(recover=True)
        await pool.queue.join()
        await pool.stop()

    asyncio.run(restart())
    assert "done" not in client.call_ids
    assert set(client.call_ids) <= {"pending_a", "pending_b"}
    assert c.execute("SELECT COUNT(*) FROM verdicts WHERE call_id='done'").fetchone()[0] == done_verdicts
    assert c.execute("SELECT COUNT(*) FROM ledger WHERE state IN ('RECEIVED','TRANSCRIBED')").fetchone()[0] == 0
    assert ledger.reconcile(c, require_all_terminal=True)["reconciled"] is True
