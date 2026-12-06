"""Call lifecycle ledger state machine, crash recovery, and reconciliation."""
from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timezone
from typing import Any, Optional

from .models import LedgerState

logger = logging.getLogger(__name__)

ALLOWED_TRANSITIONS: dict[LedgerState, frozenset[LedgerState]] = {
    LedgerState.RECEIVED: frozenset(
        {
            LedgerState.TRANSCRIBED,
            LedgerState.AUDITED,
            LedgerState.PARTIAL,
            LedgerState.UNAUDITABLE,
            LedgerState.FAILED,
        }
    ),
    LedgerState.TRANSCRIBED: frozenset(
        {
            LedgerState.AUDITED,
            LedgerState.PARTIAL,
            LedgerState.UNAUDITABLE,
            LedgerState.FAILED,
        }
    ),
    LedgerState.FAILED: frozenset({LedgerState.RECEIVED}),
    LedgerState.AUDITED: frozenset(),
    LedgerState.PARTIAL: frozenset(),
    LedgerState.UNAUDITABLE: frozenset(),
}

TERMINAL_STATES: tuple[str, ...] = tuple(
    s.value for s in LedgerState if s.is_terminal
)
NON_TERMINAL_STATES: tuple[str, ...] = tuple(
    s.value for s in LedgerState if not s.is_terminal
)


class LedgerError(Exception):
    """Base error for ledger operations."""

    def __init__(self, message: str = ""):
        if message:
            logger.error("%s: %s", type(self).__name__, message)
        else:
            logger.error("%s", type(self).__name__)
        super().__init__(message)


class CallNotFoundError(LedgerError):
    """Raised when a call_id is missing from the ledger table."""

    def __init__(self, call_id: str):
        self.call_id = call_id
        super().__init__(f"Call {call_id!r} not found in ledger")


class IllegalTransitionError(LedgerError):
    """Raised when an invalid state transition is attempted."""

    def __init__(self, call_id: str, from_state: LedgerState, to_state: LedgerState):
        self.call_id = call_id
        self.from_state = from_state
        self.to_state = to_state
        super().__init__(
            f"Illegal ledger transition for {call_id}: {from_state.value} -> {to_state.value}"
        )


class ReconciliationError(LedgerError):
    """Raised when ledger invariants fail during reconciliation."""

    def __init__(self, message: str, report: dict[str, Any]):
        self.report = report
        super().__init__(message)


def now_iso() -> str:
    """Return current local-naive ISO-8601 timestamp truncated to seconds."""
    return datetime.now().replace(microsecond=0).isoformat()


def _parse_ts(ts_str: str) -> datetime:
    dt = datetime.fromisoformat(ts_str)
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def get_state(con: sqlite3.Connection, call_id: str) -> tuple[LedgerState, Optional[str], str]:
    """Return (state, reason, updated_at) for call_id, or raise CallNotFoundError."""
    row = con.execute(
        "SELECT state, reason, updated_at FROM ledger WHERE call_id = ?",
        (call_id,),
    ).fetchone()
    if row is None:
        raise CallNotFoundError(call_id)
    return LedgerState(row[0]), row[1], row[2]


def transition(
    con: sqlite3.Connection,
    call_id: str,
    to_state: LedgerState | str,
    reason: Optional[str] = None,
    ts: Optional[str] = None,
) -> LedgerState:
    """Atomically validate and apply a ledger state transition.

    Does not commit the connection so callers can group verdict writes,
    review-queue inserts, and ledger updates into a single transaction.
    """
    target = to_state if isinstance(to_state, LedgerState) else LedgerState(to_state)
    current, _, _ = get_state(con, call_id)
    if target not in ALLOWED_TRANSITIONS[current]:
        raise IllegalTransitionError(call_id, current, target)

    updated_at = ts or now_iso()
    cur = con.execute(
        "UPDATE ledger SET state = ?, reason = ?, updated_at = ? "
        "WHERE call_id = ? AND state = ?",
        (target.value, reason, updated_at, call_id, current.value),
    )
    if cur.rowcount == 0:
        # Concurrent state update raced between read and write.
        actual, _, _ = get_state(con, call_id)
        raise IllegalTransitionError(call_id, actual, target)
    return target


def get_non_terminal_calls(con: sqlite3.Connection) -> list[dict[str, Any]]:
    """Return all calls currently in non-terminal states for startup recovery."""
    placeholders = ",".join("?" for _ in NON_TERMINAL_STATES)
    rows = con.execute(
        f"SELECT call_id, state, reason, updated_at FROM ledger "
        f"WHERE state IN ({placeholders}) ORDER BY updated_at ASC, call_id ASC",
        NON_TERMINAL_STATES,
    ).fetchall()
    return [
        {
            "call_id": r[0],
            "state": r[1],
            "reason": r[2],
            "updated_at": r[3],
        }
        for r in rows
    ]


def reconcile(
    con: sqlite3.Connection,
    stuck_timeout_s: int = 600,
    now: Optional[str] = None,
    require_all_terminal: bool = True,
) -> dict[str, Any]:
    """Inspect ledger completeness, identify stuck calls, and assert invariants.

    Terminal states (AUDITED, PARTIAL, UNAUDITABLE, FAILED/DLQ) all count as
    accounted for; FAILED/DLQ calls are tracked as accounted-for-but-unresolved.
    """
    ref_dt = _parse_ts(now) if now else datetime.now().replace(microsecond=0)

    total_calls = con.execute("SELECT COUNT(*) FROM calls").fetchone()[0]
    total_ledger = con.execute("SELECT COUNT(*) FROM ledger").fetchone()[0]
    calls_without_ledger = con.execute(
        "SELECT COUNT(*) FROM calls c LEFT JOIN ledger l USING(call_id) WHERE l.call_id IS NULL"
    ).fetchone()[0]
    ledger_without_call = con.execute(
        "SELECT COUNT(*) FROM ledger l LEFT JOIN calls c USING(call_id) WHERE c.call_id IS NULL"
    ).fetchone()[0]

    raw_counts = con.execute(
        "SELECT state, COUNT(*) FROM ledger GROUP BY state"
    ).fetchall()
    by_state = {s.value: 0 for s in LedgerState}
    for state_name, count in raw_counts:
        by_state[state_name] = count

    terminal_count = sum(by_state[s] for s in TERMINAL_STATES)
    non_terminal_count = sum(by_state[s] for s in NON_TERMINAL_STATES)

    dlq_unresolved = con.execute(
        "SELECT COUNT(*) FROM dlq_items WHERE status IN ('PENDING', 'AGED_REVIEW')"
    ).fetchone()[0]

    non_terminal_rows = get_non_terminal_calls(con)
    stuck_call_ids: list[str] = []
    for item in non_terminal_rows:
        age_s = (ref_dt - _parse_ts(item["updated_at"])).total_seconds()
        if age_s >= stuck_timeout_s:
            stuck_call_ids.append(item["call_id"])

    unaccounted_count = calls_without_ledger + ledger_without_call + (
        non_terminal_count if require_all_terminal else 0
    )
    reconciled = (
        calls_without_ledger == 0
        and ledger_without_call == 0
        and total_ledger == terminal_count
    )

    report: dict[str, Any] = {
        "total_calls": total_calls,
        "total_ledger": total_ledger,
        "terminal_count": terminal_count,
        "non_terminal_count": non_terminal_count,
        "dlq_unresolved_count": dlq_unresolved,
        "calls_without_ledger": calls_without_ledger,
        "ledger_without_call": ledger_without_call,
        "stuck_call_ids": stuck_call_ids,
        "by_state": by_state,
        "unaccounted_count": unaccounted_count,
        "reconciled": reconciled,
    }

    if stuck_call_ids:
        logger.warning(
            "Reconciliation found %d stuck non-terminal call(s) past %ss timeout: %s",
            len(stuck_call_ids),
            stuck_timeout_s,
            stuck_call_ids[:10],
        )

    if calls_without_ledger or ledger_without_call:
        msg = (
            f"Call/ledger mismatch: calls_without_ledger={calls_without_ledger}, "
            f"ledger_without_call={ledger_without_call}"
        )
        raise ReconciliationError(msg, report)
    if require_all_terminal and total_ledger != terminal_count:
        msg = (
            f"Unreconciled calls remain: total_ledger={total_ledger}, "
            f"terminal_count={terminal_count}, non_terminal={non_terminal_count}"
        )
        raise ReconciliationError(msg, report)
    return report
