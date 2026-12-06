"""Idempotent single-transaction call ingestion and schema validation."""
from __future__ import annotations

import json
import logging
import math
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional

from .ledger import now_iso
from .models import LedgerState

logger = logging.getLogger(__name__)

VALID_SPEAKERS = frozenset({"agent", "borrower"})


class IngestError(Exception):
    """Base error for call ingestion."""

    def __init__(self, message: str = ""):
        if message:
            logger.error("%s: %s", type(self).__name__, message)
        else:
            logger.error("%s", type(self).__name__)
        super().__init__(message)


class RedeliveryConflictError(IngestError):
    """Raised when an existing call_id is redelivered with a different payload."""

    def __init__(self, call_id: str, reason: str = "payload mismatch"):
        self.call_id = call_id
        self.reason = reason
        super().__init__(f"Conflicting redelivery for call_id={call_id!r}: {reason}")


@dataclass(frozen=True)
class IngestResult:
    """Outcome of ingesting a single call record."""

    call_id: str
    status: str  # 'new' | 'redelivery' | 'failed' | 'unauditable'
    ledger_state: LedgerState
    reason: Optional[str] = None


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _check_prob(value: Any) -> bool:
    return _is_finite_number(value) and 0.0 <= float(value) <= 1.0


def validate_record(rec: dict[str, Any]) -> Optional[str]:
    """Validate an incoming call payload at ingest time.

    Returns a 'VALIDATION:*' error code on failure, or None when valid.
    """
    if not isinstance(rec, dict):
        return "VALIDATION:invalid_record"
    cid = rec.get("call_id")
    if not isinstance(cid, str) or not cid.strip():
        return "VALIDATION:missing_call_id"

    md = rec.get("metadata")
    if md is None:
        md = {}
    if not isinstance(md, dict):
        return "VALIDATION:invalid_metadata"

    started_at = md.get("started_at")
    if not isinstance(started_at, str) or not started_at.strip():
        return "VALIDATION:missing_started_at"
    try:
        datetime.fromisoformat(started_at)
    except ValueError:
        return "VALIDATION:invalid_started_at"

    turns = rec.get("turns")
    if not isinstance(turns, list):
        return "VALIDATION:missing_turns"

    prev_end = 0.0
    for turn in turns:
        if not isinstance(turn, dict):
            return "VALIDATION:invalid_turn"
        if turn.get("speaker") not in VALID_SPEAKERS:
            return "VALIDATION:unknown_speaker"
        if not isinstance(turn.get("text"), str):
            return "VALIDATION:missing_text"

        start, end = turn.get("start"), turn.get("end")
        if not _is_finite_number(start) or not _is_finite_number(end):
            return "VALIDATION:invalid_timestamps"
        start_f, end_f = float(start), float(end)
        if start_f < 0.0 or not (start_f < end_f):
            return "VALIDATION:end_before_start"
        if start_f < prev_end:
            return "VALIDATION:out_of_order"
        prev_end = end_f

        for prob_key in ("asr_conf", "lang_prob", "no_speech_prob"):
            val = turn.get(prob_key)
            if val is not None and not _check_prob(val):
                return f"VALIDATION:invalid_{prob_key}"

        cr = turn.get("compression_ratio")
        if cr is not None and (not _is_finite_number(cr) or float(cr) <= 0.0):
            return "VALIDATION:invalid_compression_ratio"

    return None


def _canonical_turns(turns: Any) -> Optional[str]:
    if not isinstance(turns, list) or len(turns) == 0:
        return None
    return json.dumps(turns, ensure_ascii=False, sort_keys=True)


def _call_row_tuple(rec: dict[str, Any], source: str) -> tuple[Any, ...]:
    md = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {}
    return (
        rec["call_id"],
        md.get("campaign_id"),
        md.get("bot_version"),
        md.get("started_at"),
        md.get("ended_at"),
        md.get("language"),
        md.get("due_date"),
        md.get("disposition") or md.get("telephony_disposition"),
        md.get("recording_url"),
        md.get("agent_id"),
        md.get("org_id"),
        md.get("installment_id"),
        source,
    )


def _check_existing_payload(
    con: sqlite3.Connection,
    rec: dict[str, Any],
    source: str,
) -> Optional[IngestResult]:
    """Return IngestResult for an identical redelivery, or raise on conflict."""
    cid = rec["call_id"]
    existing_call = con.execute(
        "SELECT call_id, campaign_id, bot_version, started_at, ended_at, language, "
        "due_date, telephony_disposition, recording_url, agent_id, org_id, installment_id, source "
        "FROM calls WHERE call_id = ?",
        (cid,),
    ).fetchone()
    if existing_call is None:
        return None

    incoming_call = _call_row_tuple(rec, source)
    if existing_call != incoming_call:
        raise RedeliveryConflictError(cid, "metadata mismatch on existing call_id")

    existing_tx = con.execute(
        "SELECT turns_json FROM transcripts WHERE call_id = ?",
        (cid,),
    ).fetchone()
    existing_turns = (
        json.dumps(json.loads(existing_tx[0]), ensure_ascii=False, sort_keys=True)
        if existing_tx is not None
        else None
    )
    incoming_turns = _canonical_turns(rec.get("turns"))
    if existing_turns != incoming_turns:
        raise RedeliveryConflictError(cid, "transcript turns mismatch on existing call_id")

    state_row = con.execute(
        "SELECT state, reason FROM ledger WHERE call_id = ?",
        (cid,),
    ).fetchone()
    state = LedgerState(state_row[0]) if state_row else LedgerState.RECEIVED
    reason = state_row[1] if state_row else None
    return IngestResult(call_id=cid, status="redelivery", ledger_state=state, reason=reason)


def _run_in_tx(con: sqlite3.Connection, fn):
    if con.in_transaction:
        con.execute("SAVEPOINT ingest_call_sp")
        try:
            res = fn()
        except Exception:
            con.execute("ROLLBACK TO SAVEPOINT ingest_call_sp")
            con.execute("RELEASE SAVEPOINT ingest_call_sp")
            raise
        con.execute("RELEASE SAVEPOINT ingest_call_sp")
        return res
    with con:
        return fn()


def ingest_call(
    con: sqlite3.Connection,
    rec: dict[str, Any],
    source: str = "synthetic",
    ts: Optional[str] = None,
) -> IngestResult:
    """Ingest a call record atomically across calls, transcripts, and ledger.

    - Identical redelivery of an existing call_id is an idempotent no-op.
    - Conflicting redelivery raises RedeliveryConflictError without dropping data.
    - Validation failures persist the call row and mark ledger FAILED:VALIDATION:*.
    - Empty transcripts mark ledger UNAUDITABLE:NO_CONTENT.
    - Valid transcripts store turns (never labels) and mark ledger RECEIVED.
    """
    cid = rec.get("call_id")
    if not isinstance(cid, str) or not cid.strip():
        raise IngestError("Cannot ingest record without a non-empty string call_id")

    created_ts = ts or now_iso()

    def _op() -> IngestResult:
        redelivery = _check_existing_payload(con, rec, source)
        if redelivery is not None:
            return redelivery

        err = validate_record(rec)
        con.execute(
            "INSERT INTO calls ("
            "call_id, campaign_id, bot_version, started_at, ended_at, language, "
            "due_date, telephony_disposition, recording_url, agent_id, org_id, installment_id, source"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            _call_row_tuple(rec, source),
        )

        if err:
            logger.warning("Ingest validation failed for call_id=%s: %s", cid, err)
            con.execute(
                "INSERT INTO ledger (call_id, state, reason, updated_at) VALUES (?,?,?,?)",
                (cid, LedgerState.FAILED.value, err, created_ts),
            )
            return IngestResult(
                call_id=cid,
                status="failed",
                ledger_state=LedgerState.FAILED,
                reason=err,
            )

        turns = rec["turns"]
        if len(turns) == 0:
            logger.warning("Ingested empty transcript for call_id=%s -> UNAUDITABLE:NO_CONTENT", cid)
            con.execute(
                "INSERT INTO ledger (call_id, state, reason, updated_at) VALUES (?,?,?,?)",
                (cid, LedgerState.UNAUDITABLE.value, "NO_CONTENT", created_ts),
            )
            return IngestResult(
                call_id=cid,
                status="unauditable",
                ledger_state=LedgerState.UNAUDITABLE,
                reason="NO_CONTENT",
            )

        con.execute(
            "INSERT INTO transcripts (call_id, turns_json, created_at) VALUES (?,?,?)",
            (cid, json.dumps(turns, ensure_ascii=False), created_ts),
        )
        con.execute(
            "INSERT INTO ledger (call_id, state, reason, updated_at) VALUES (?,?,?,?)",
            (cid, LedgerState.RECEIVED.value, None, created_ts),
        )
        return IngestResult(
            call_id=cid,
            status="new",
            ledger_state=LedgerState.RECEIVED,
            reason=None,
        )

    return _run_in_tx(con, _op)


def ingest_jsonl(
    con: sqlite3.Connection,
    path: str | Path,
    source: str = "synthetic",
    ts: Optional[str] = None,
) -> list[IngestResult]:
    """Ingest all JSONL records from path in order."""
    results: list[IngestResult] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        results.append(ingest_call(con, rec, source=source, ts=ts))
    return results
