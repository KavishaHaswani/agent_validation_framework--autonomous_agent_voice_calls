"""Exhaustive ledger transition matrix and reconciliation-query tests."""
from __future__ import annotations

import pytest

from auditor import db, ledger
from auditor.models import LedgerState

ALL_STATES = list(LedgerState)


def con():
    c = db.connect(":memory:")
    db.init_schema(c)
    return c


def add_call(c, call_id="c1", state=LedgerState.RECEIVED, updated_at="2026-11-01T10:00:00"):
    c.execute(
        "INSERT INTO calls (call_id, started_at, source) VALUES (?,?,?)",
        (call_id, "2026-11-01T10:00:00", "synthetic"),
    )
    c.execute(
        "INSERT INTO ledger (call_id, state, reason, updated_at) VALUES (?,?,?,?)",
        (call_id, state.value, None, updated_at),
    )
    c.commit()


@pytest.mark.parametrize("start", ALL_STATES)
@pytest.mark.parametrize("target", ALL_STATES)
def test_transition_matrix_matches_allowed_transitions(start, target):
    c = con()
    add_call(c, state=start)
    allowed = target in ledger.ALLOWED_TRANSITIONS[start]
    if allowed:
        with c:
            result = ledger.transition(c, "c1", target, ts="2026-11-01T10:01:00")
        assert result == target
        assert ledger.get_state(c, "c1")[0] == target
    else:
        with pytest.raises(ledger.IllegalTransitionError) as exc:
            ledger.transition(c, "c1", target, ts="2026-11-01T10:01:00")
        assert exc.value.from_state == start
        assert exc.value.to_state == target
        assert ledger.get_state(c, "c1")[0] == start


def test_terminal_states_have_no_outgoing_edges():
    assert ledger.ALLOWED_TRANSITIONS[LedgerState.AUDITED] == frozenset()
    assert ledger.ALLOWED_TRANSITIONS[LedgerState.PARTIAL] == frozenset()
    assert ledger.ALLOWED_TRANSITIONS[LedgerState.UNAUDITABLE] == frozenset()
    assert LedgerState.FAILED.is_terminal


def test_failed_replay_is_the_only_way_back_to_received():
    c = con()
    add_call(c, state=LedgerState.FAILED)
    with c:
        ledger.transition(c, "c1", LedgerState.RECEIVED, reason="DLQ_REPLAY", ts="2026-11-01T10:05:00")
    assert ledger.get_state(c, "c1")[:2] == (LedgerState.RECEIVED, "DLQ_REPLAY")


def test_reconciliation_query_counts_terminal_nonterminal_and_unaccounted():
    c = con()
    add_call(c, "done", LedgerState.AUDITED)
    add_call(c, "failed", LedgerState.FAILED)
    add_call(c, "pending", LedgerState.RECEIVED, updated_at="2026-11-01T10:00:00")

    report = ledger.reconcile(c, now="2026-11-01T10:15:00", require_all_terminal=False)
    assert report["total_calls"] == 3
    assert report["total_ledger"] == 3
    assert report["terminal_count"] == 2
    assert report["non_terminal_count"] == 1
    # With require_all_terminal=False the query reports counts but does not
    # add non-terminal calls to the unaccounted total.
    assert report["unaccounted_count"] == 0
    assert report["reconciled"] is False
    assert report["stuck_call_ids"] == ["pending"]

    with pytest.raises(ledger.ReconciliationError) as exc:
        ledger.reconcile(c, now="2026-11-01T10:15:00", require_all_terminal=True)
    assert exc.value.report["non_terminal_count"] == 1

    with c:
        ledger.transition(c, "pending", LedgerState.UNAUDITABLE, reason="NO_CONTENT", ts="2026-11-01T10:16:00")
    final = ledger.reconcile(c, now="2026-11-01T10:16:00", require_all_terminal=True)
    assert final["reconciled"] is True
    assert final["unaccounted_count"] == 0
    assert final["terminal_count"] == 3


def test_reconciliation_detects_orphan_ledger_and_missing_ledger_rows():
    c = con()
    add_call(c, "ok")
    c.execute("PRAGMA foreign_keys=OFF")
    c.execute("INSERT INTO calls (call_id, started_at, source) VALUES ('orphan','2026-11-01T10:00:00','synthetic')")
    c.execute("INSERT INTO ledger (call_id, state, reason, updated_at) VALUES ('ghost','RECEIVED',NULL,'2026-11-01T10:00:00')")
    c.commit()
    with pytest.raises(ledger.ReconciliationError) as exc:
        ledger.reconcile(c, require_all_terminal=False)
    report = exc.value.report
    assert report["calls_without_ledger"] == 1
    assert report["ledger_without_call"] == 1


def test_get_non_terminal_calls_is_ordered_and_excludes_terminal_states():
    c = con()
    add_call(c, "late", LedgerState.RECEIVED, "2026-11-01T10:05:00")
    add_call(c, "early", LedgerState.TRANSCRIBED, "2026-11-01T10:01:00")
    add_call(c, "done", LedgerState.AUDITED, "2026-11-01T09:00:00")
    assert [row["call_id"] for row in ledger.get_non_terminal_calls(c)] == ["early", "late"]


def test_missing_call_raises_call_not_found():
    c = con()
    with pytest.raises(ledger.CallNotFoundError):
        ledger.transition(c, "missing", LedgerState.AUDITED)
