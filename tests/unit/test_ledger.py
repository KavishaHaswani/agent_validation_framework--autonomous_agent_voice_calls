"""Unit tests for the call lifecycle ledger state machine and reconciliation."""
from __future__ import annotations

import logging
import pytest

from auditor import db, ledger
from auditor.models import LedgerState


def _make_con():
    con = db.connect(":memory:")
    db.init_schema(con)
    return con


def _insert_call(con, call_id: str, state: LedgerState = LedgerState.RECEIVED, updated_at: str = "2026-11-01T10:00:00"):
    with con:
        con.execute(
            "INSERT INTO calls (call_id, started_at, source) VALUES (?,?,?)",
            (call_id, "2026-11-01T10:00:00", "synthetic"),
        )
        con.execute(
            "INSERT INTO ledger (call_id, state, reason, updated_at) VALUES (?,?,?,?)",
            (call_id, state.value, None, updated_at),
        )


def test_valid_transitions_and_dlq_replay():
    con = _make_con()
    _insert_call(con, "c1")
    _insert_call(con, "c2")
    _insert_call(con, "c3")
    _insert_call(con, "c4")

    with con:
        ledger.transition(con, "c1", LedgerState.TRANSCRIBED, ts="2026-11-01T10:01:00")
        ledger.transition(con, "c1", LedgerState.AUDITED, ts="2026-11-01T10:02:00")
        ledger.transition(con, "c2", LedgerState.PARTIAL, reason="PARTIAL_COVERAGE", ts="2026-11-01T10:02:00")
        ledger.transition(con, "c3", LedgerState.UNAUDITABLE, reason="LOW_CONFIDENCE", ts="2026-11-01T10:02:00")
        ledger.transition(con, "c4", LedgerState.FAILED, reason="LLM_TIMEOUT", ts="2026-11-01T10:02:00")

    assert ledger.get_state(con, "c1")[0] == LedgerState.AUDITED
    assert ledger.get_state(con, "c2")[:2] == (LedgerState.PARTIAL, "PARTIAL_COVERAGE")
    assert ledger.get_state(con, "c3")[:2] == (LedgerState.UNAUDITABLE, "LOW_CONFIDENCE")
    assert ledger.get_state(con, "c4")[:2] == (LedgerState.FAILED, "LLM_TIMEOUT")

    # DLQ replay: FAILED -> RECEIVED -> AUDITED
    with con:
        ledger.transition(con, "c4", LedgerState.RECEIVED, reason="DLQ_REPLAY", ts="2026-11-01T10:15:00")
        ledger.transition(con, "c4", LedgerState.AUDITED, ts="2026-11-01T10:16:00")
    assert ledger.get_state(con, "c4")[0] == LedgerState.AUDITED


@pytest.mark.parametrize(
    "start_state,bad_target",
    [
        (LedgerState.AUDITED, LedgerState.RECEIVED),
        (LedgerState.AUDITED, LedgerState.FAILED),
        (LedgerState.AUDITED, LedgerState.AUDITED),
        (LedgerState.PARTIAL, LedgerState.AUDITED),
        (LedgerState.UNAUDITABLE, LedgerState.AUDITED),
        (LedgerState.RECEIVED, LedgerState.RECEIVED),
        (LedgerState.TRANSCRIBED, LedgerState.RECEIVED),
        (LedgerState.FAILED, LedgerState.AUDITED),
    ],
)
def test_illegal_transitions_rejected(start_state: LedgerState, bad_target: LedgerState):
    con = _make_con()
    _insert_call(con, "c_bad", state=start_state)

    with pytest.raises(ledger.IllegalTransitionError) as exc_info:
        ledger.transition(con, "c_bad", bad_target)

    assert exc_info.value.call_id == "c_bad"
    assert exc_info.value.from_state == start_state
    assert exc_info.value.to_state == bad_target


def test_missing_call_raises_call_not_found():
    con = _make_con()
    with pytest.raises(ledger.CallNotFoundError) as exc_info:
        ledger.get_state(con, "missing_call")
    assert exc_info.value.call_id == "missing_call"


def test_get_non_terminal_calls_ordering_and_filtering():
    con = _make_con()
    _insert_call(con, "c_late", LedgerState.RECEIVED, "2026-11-01T10:05:00")
    _insert_call(con, "c_early", LedgerState.TRANSCRIBED, "2026-11-01T10:01:00")
    _insert_call(con, "c_done", LedgerState.AUDITED, "2026-11-01T09:00:00")

    pending = ledger.get_non_terminal_calls(con)
    assert [row["call_id"] for row in pending] == ["c_early", "c_late"]


def test_reconcile_stuck_detection_and_terminal_accounting():
    con = _make_con()
    _insert_call(con, "c_stuck", LedgerState.RECEIVED, "2026-11-01T10:00:00")
    _insert_call(con, "c_fresh", LedgerState.RECEIVED, "2026-11-01T10:12:00")
    _insert_call(con, "c_dlq", LedgerState.FAILED, "2026-11-01T10:00:00")
    with con:
        con.execute(
            "INSERT INTO dlq_items VALUES ('c_dlq', 5, 0, '2026-11-01T10:00:00', '2026-11-01T10:00:00', 'timeout', NULL, 'PENDING')"
        )

    report = ledger.reconcile(
        con,
        stuck_timeout_s=600,
        now="2026-11-01T10:15:00",
        require_all_terminal=False,
    )
    assert report["stuck_call_ids"] == ["c_stuck"]
    assert report["reconciled"] is False
    assert report["dlq_unresolved_count"] == 1

    with pytest.raises(ledger.ReconciliationError):
        ledger.reconcile(con, stuck_timeout_s=600, now="2026-11-01T10:15:00", require_all_terminal=True)

    with con:
        ledger.transition(con, "c_stuck", LedgerState.AUDITED, ts="2026-11-01T10:16:00")
        ledger.transition(con, "c_fresh", LedgerState.UNAUDITABLE, reason="NO_CONTENT", ts="2026-11-01T10:16:00")

    final_report = ledger.reconcile(con, require_all_terminal=True)
    assert final_report["reconciled"] is True
    assert final_report["terminal_count"] == 3
    assert final_report["unaccounted_count"] == 0
    assert final_report["dlq_unresolved_count"] == 1


def test_reconcile_detects_missing_ledger_row():
    con = _make_con()
    with con:
        con.execute("INSERT INTO calls (call_id, started_at, source) VALUES ('orphan', '2026-11-01T10:00:00', 'synthetic')")

    with pytest.raises(ledger.ReconciliationError) as exc_info:
        ledger.reconcile(con, require_all_terminal=False)
    assert exc_info.value.report["calls_without_ledger"] == 1


def test_ledger_errors_emit_logs(caplog):
    con = _make_con()
    with caplog.at_level(logging.ERROR, logger="auditor.ledger"):
        ledger.LedgerError("base error check")
        with pytest.raises(ledger.CallNotFoundError):
            ledger.get_state(con, "nope")

    assert "LedgerError: base error check" in caplog.text
    assert "CallNotFoundError: Call 'nope' not found in ledger" in caplog.text
