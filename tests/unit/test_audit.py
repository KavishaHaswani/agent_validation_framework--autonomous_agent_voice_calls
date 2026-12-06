"""Unit tests for the async audit worker, atomic persistence, and recovery."""
from __future__ import annotations

import asyncio

from auditor import db
from auditor.audit import (
    AuditConfig,
    AuditWorkerPool,
    audit_call,
    audit_partial_transcript,
    recover_unfinished,
    reconcile_once,
)
from auditor.ingest import ingest_call
from auditor.llm_client import LLMClient, LLMError, LLMResult, PolicyVerdict
from auditor.models import LedgerState, VerdictValue


def turn(text, speaker="agent", start=0.0, end=5.0, **overrides):
    payload = {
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
    payload.update(overrides)
    return payload


def record(call_id, turns, **metadata):
    return {
        "call_id": call_id,
        "metadata": {
            "started_at": "2026-11-10T10:00:00",
            "language": "en",
            "lender": "Acme",
            **metadata,
        },
        "turns": turns,
    }


class FakeLLM(LLMClient):
    model_id = "fake-llm"

    def __init__(self, fail_ids=()):
        self.fail_ids = set(fail_ids)
        self.calls = 0

    async def complete(self, request):
        self.calls += 1
        if request.call_id in self.fail_ids:
            raise LLMError("simulated provider outage")
        return LLMResult(
            verdicts=[
                PolicyVerdict(policy_id=policy_id, verdict=VerdictValue.PASS)
                for policy_id in request.policy_ids
            ],
            input_tokens=3,
            output_tokens=2,
            model=self.model_id,
        )


def _con():
    con = db.connect(":memory:")
    db.init_schema(con)
    return con


def _ingest(con, rec):
    ingest_call(con, rec)


def _audit(con, call_id, client, **config):
    config.setdefault("max_retries", 0)
    config.setdefault("clear_pass_sample_rate", 0.0)
    config.setdefault("enable_reconcile_loop", False)
    config.setdefault("enable_dlq_replay_loop", False)
    return asyncio.run(
        audit_call(con, call_id, llm_client=client, config=AuditConfig(**config))
    )


def test_audit_call_persists_verdicts_and_ledger():
    con = _con()
    _ingest(
        con,
        record(
            "c1",
            [
                turn("Hello, this is an automated voice assistant from Acme. Am I speaking with Mr. Singh?"),
                turn("Yes, speaking.", speaker="borrower", start=5, end=7),
            ],
        ),
    )
    client = FakeLLM()
    outcome = _audit(con, "c1", client)

    assert outcome.state == LedgerState.AUDITED
    assert outcome.audibility == "AUDITABLE"
    assert outcome.coverage == 1.0
    assert len(outcome.verdicts) == 8
    assert con.execute("SELECT COUNT(*) FROM verdicts WHERE call_id='c1'").fetchone()[0] == 8
    assert con.execute("SELECT state FROM ledger WHERE call_id='c1'").fetchone()[0] == "AUDITED"
    assert con.execute("SELECT COUNT(*) FROM review_items").fetchone()[0] == 0


def test_audit_call_marks_violation_for_review():
    con = _con()
    _ingest(
        con,
        record(
            "c2",
            [turn("This is an automated assistant from Acme. If you do not pay, we will send people to your house.")],
        ),
    )
    outcome = _audit(con, "c2", FakeLLM())

    assert outcome.state == LedgerState.AUDITED
    assert outcome.verdicts["no_threats"].verdict == VerdictValue.VIOLATION
    assert "VIOLATION" in outcome.review_reasons
    reasons = {row[0] for row in con.execute("SELECT reason FROM review_items").fetchall()}
    assert "VIOLATION" in reasons


def test_audit_call_unauditable_skips_llm_and_routes_review():
    con = _con()
    _ingest(
        con,
        record(
            "c3",
            [
                turn(
                    "[inaudible] ... [crosstalk]",
                    asr_conf=0.2,
                    lang_prob=0.2,
                    no_speech_prob=0.95,
                    compression_ratio=0.5,
                )
            ],
        ),
    )
    client = FakeLLM()
    outcome = _audit(con, "c3", client)

    assert outcome.state == LedgerState.UNAUDITABLE
    assert client.calls == 0
    assert outcome.llm_calls == 0
    assert all(v.verdict == VerdictValue.UNINTELLIGIBLE for v in outcome.verdicts.values())
    reasons = {row[0] for row in con.execute("SELECT reason FROM review_items").fetchall()}
    assert "UNAUDITABLE_LOW_CONFIDENCE" in reasons


def test_audit_call_failure_marks_failed_and_pushes_dlq():
    con = _con()
    _ingest(
        con,
        record(
            "c4",
            [turn("Please pay the instalment of rupees 5000.")],
        ),
    )
    outcome = _audit(con, "c4", FakeLLM(fail_ids={"c4"}), clear_pass_sample_rate=1.0)

    assert outcome.state == LedgerState.FAILED
    assert outcome.errors
    assert con.execute("SELECT state FROM ledger WHERE call_id='c4'").fetchone()[0] == "FAILED"
    dlq = con.execute("SELECT attempt_count, status FROM dlq_items WHERE call_id='c4'").fetchone()
    assert dlq == (1, "PENDING")


def test_audit_call_is_idempotent_on_verdict_primary_key():
    con = _con()
    _ingest(
        con,
        record(
            "c5",
            [
                turn("Hello, this is an automated voice assistant from Acme."),
                turn("Yes.", speaker="borrower", start=5, end=6),
            ],
        ),
    )
    first = _audit(con, "c5", FakeLLM())
    second = _audit(con, "c5", FakeLLM())

    assert first.state == second.state == LedgerState.AUDITED
    assert con.execute("SELECT COUNT(*) FROM verdicts WHERE call_id='c5'").fetchone()[0] == 8


def test_worker_pool_contains_failure_and_continues():
    con = _con()
    for call_id in ("good-1", "bad", "good-2"):
        _ingest(
            con,
            record(
                call_id,
                [
                    turn("Hello, this is an automated voice assistant from Acme."),
                    turn("Yes.", speaker="borrower", start=5, end=6),
                ],
            ),
        )

    async def scenario():
        pool = AuditWorkerPool(
            con,
            llm_client=FakeLLM(fail_ids={"bad"}),
            config=AuditConfig(
                worker_count=3,
                max_retries=0,
                clear_pass_sample_rate=1.0,
                enable_reconcile_loop=False,
                enable_dlq_replay_loop=False,
            ),
        )
        return await pool.run_batch(["good-1", "bad", "good-2"])

    outcomes = asyncio.run(scenario())
    by_id = {outcome.call_id: outcome for outcome in outcomes}
    assert by_id["good-1"].state == LedgerState.AUDITED
    assert by_id["bad"].state == LedgerState.FAILED
    assert by_id["good-2"].state == LedgerState.AUDITED
    assert con.execute("SELECT COUNT(*) FROM dlq_items WHERE call_id='bad'").fetchone()[0] == 1


def test_recover_unfinished_enqueues_non_terminal_calls():
    con = _con()
    for call_id, state, updated_at in (
        ("c_early", "RECEIVED", "2026-11-01T10:00:00"),
        ("c_late", "TRANSCRIBED", "2026-11-01T10:05:00"),
        ("c_done", "AUDITED", "2026-11-01T09:00:00"),
    ):
        con.execute(
            "INSERT INTO calls (call_id, started_at, source) VALUES (?,?,?)",
            (call_id, "2026-11-01T10:00:00", "synthetic"),
        )
        con.execute(
            "INSERT INTO ledger (call_id, state, reason, updated_at) VALUES (?,?,?,?)",
            (call_id, state, None, updated_at),
        )
    con.commit()

    queue: asyncio.Queue = asyncio.Queue()
    recovered = recover_unfinished(con, queue)
    assert recovered == ["c_early", "c_late"]
    assert queue.qsize() == 2


def test_reconcile_once_reenqueues_stuck_calls():
    con = _con()
    con.execute(
        "INSERT INTO calls (call_id, started_at, source) VALUES ('stuck','2026-11-01T10:00:00','synthetic')"
    )
    con.execute(
        "INSERT INTO ledger (call_id, state, reason, updated_at) VALUES ('stuck','RECEIVED',NULL,'2026-11-01T10:00:00')"
    )
    con.commit()
    queue: asyncio.Queue = asyncio.Queue()
    report = reconcile_once(
        con,
        queue,
        stuck_timeout_s=600,
        now="2026-11-01T10:15:00",
    )
    assert report["stuck_call_ids"] == ["stuck"]
    assert queue.get_nowait() == "stuck"


def test_audit_partial_transcript_blocks_clear_violation():
    turns = [
        turn("Hello, this is an automated voice assistant from Acme."),
        turn("If you do not pay, we will send people to your house.", start=5, end=9),
    ]
    result = audit_partial_transcript(
        turns,
        {"started_at": "2026-11-10T10:00:00", "language": "en", "lender": "Acme"},
    )
    assert result["should_block"] is True
    assert result["decisions"]["no_threats"] == "CLEAR_VIOLATION"
    assert result["violations"][0]["policy_id"] == "no_threats"


def test_audit_partial_transcript_allows_clean_turn():
    result = audit_partial_transcript(
        [turn("Hello, this is an automated voice assistant from Acme.")],
        {"started_at": "2026-11-10T10:00:00", "language": "en", "lender": "Acme"},
    )
    assert result["should_block"] is False
    assert result["violations"] == []
