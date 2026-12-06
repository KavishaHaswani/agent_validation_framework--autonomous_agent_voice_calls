"""Human review queue queries, call detail, decisions, and precision metrics."""
from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter, defaultdict
from typing import Any, Optional

from .ledger import now_iso
from .models import ReviewDecision

OPEN = "OPEN"
DECIDED = "DECIDED"
_REASON_ALIASES = {
    "LOW_CONFIDENCE": "UNAUDITABLE_LOW_CONFIDENCE",
    "GIBBERISH": "UNAUDITABLE_GIBBERISH",
    "UNSUPPORTED_LANGUAGE": "UNAUDITABLE_UNSUPPORTED_LANGUAGE",
}


def _upper(value: Any) -> Optional[str]:
    if value is None or value == "":
        return None
    if hasattr(value, "value"):
        value = value.value
    return str(value).strip().upper()


def _call_row_to_dict(row: sqlite3.Row | tuple, columns: list[str]) -> dict[str, Any]:
    return {name: row[index] for index, name in enumerate(columns)}


_CALL_COLUMNS = [
    "call_id",
    "campaign_id",
    "bot_version",
    "started_at",
    "ended_at",
    "language",
    "due_date",
    "telephony_disposition",
    "recording_url",
    "agent_id",
    "org_id",
    "installment_id",
    "source",
]


def _review_item_dict(row: sqlite3.Row | tuple) -> dict[str, Any]:
    keys = [
        "item_id",
        "call_id",
        "reason",
        "status",
        "created_at",
        "started_at",
        "ended_at",
        "language",
        "telephony_disposition",
        "campaign_id",
        "agent_id",
        "org_id",
        "ledger_state",
        "ledger_reason",
        "verdict_count",
        "violation_count",
    ]
    item = {key: row[index] for index, key in enumerate(keys)}
    item["state"] = item["ledger_state"]
    item["call_started_at"] = item["started_at"]
    return item


def list_review_items(
    con: sqlite3.Connection,
    status: Optional[str] = None,
    reason: Optional[str] = None,
    *,
    call_id: Optional[str] = None,
    limit: Optional[int] = None,
    offset: int = 0,
    order: str = "newest",
) -> list[dict[str, Any]]:
    """List review items joined with call, ledger, and verdict summary data."""
    clauses: list[str] = []
    params: list[Any] = []
    if call_id:
        clauses.append("ri.call_id = ?")
        params.append(str(call_id))
    status_value = _upper(status)
    reason_value = _upper(reason)
    if status_value:
        clauses.append("ri.status = ?")
        params.append(status_value)
    if reason_value:
        clauses.append("ri.reason = ?")
        params.append(reason_value)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    direction = "ASC" if str(order).lower() == "oldest" else "DESC"
    sql = (
        "SELECT ri.item_id, ri.call_id, ri.reason, ri.status, ri.created_at, "
        "c.started_at, c.ended_at, c.language, c.telephony_disposition, "
        "c.campaign_id, c.agent_id, c.org_id, l.state, l.reason, "
        "COALESCE(v.verdict_count, 0), COALESCE(v.violation_count, 0) "
        "FROM review_items ri "
        "JOIN calls c ON c.call_id = ri.call_id "
        "LEFT JOIN ledger l ON l.call_id = ri.call_id "
        "LEFT JOIN ("
        "  SELECT call_id, COUNT(*) AS verdict_count, "
        "         SUM(CASE WHEN verdict = 'VIOLATION' THEN 1 ELSE 0 END) AS violation_count "
        "  FROM verdicts GROUP BY call_id"
        ") v ON v.call_id = ri.call_id"
        f"{where} ORDER BY ri.created_at {direction}, ri.item_id {direction}"
    )
    if limit is not None:
        sql += " LIMIT ?"
        params.append(max(0, int(limit)))
        if offset:
            sql += " OFFSET ?"
            params.append(max(0, int(offset)))
    elif offset:
        sql += " LIMIT -1 OFFSET ?"
        params.append(max(0, int(offset)))
    rows = con.execute(sql, params).fetchall()
    return [_review_item_dict(row) for row in rows]


def list_pending_reviews(
    con: sqlite3.Connection,
    reason: Optional[str] = None,
    *,
    call_id: Optional[str] = None,
    limit: Optional[int] = None,
    offset: int = 0,
) -> list[dict[str, Any]]:
    return list_review_items(
        con, OPEN, reason, call_id=call_id, limit=limit, offset=offset
    )


def review_queue(
    con: sqlite3.Connection,
    status: Optional[str] = None,
    reason: Optional[str] = None,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    return list_review_items(con, status, reason, **kwargs)


def review_queue_summary(con: sqlite3.Connection) -> dict[str, Any]:
    by_status = dict(
        con.execute("SELECT status, COUNT(*) FROM review_items GROUP BY status").fetchall()
    )
    by_reason = dict(
        con.execute("SELECT reason, COUNT(*) FROM review_items GROUP BY reason").fetchall()
    )
    total = con.execute("SELECT COUNT(*) FROM review_items").fetchone()[0]
    return {
        "total": total,
        "open": int(by_status.get(OPEN, 0)),
        "decided": int(by_status.get(DECIDED, 0)),
        "by_status": by_status,
        "by_reason": by_reason,
    }


# ------------------------------------------------------------------ call detail / evidence
def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", (text or "").lower())
        if len(token) > 2
    }


def _find_evidence_span(
    turns: list[dict[str, Any]],
    evidence: Optional[str],
) -> tuple[Optional[int], Optional[int], Optional[int], Optional[float], Optional[float]]:
    if not evidence:
        return None, None, None, None, None
    needle = _normalize_text(evidence)
    if not needle:
        return None, None, None, None, None
    for index, turn in enumerate(turns):
        haystack = _normalize_text(str(turn.get("text") or ""))
        pos = haystack.find(needle)
        if pos >= 0:
            return (
                index,
                pos,
                pos + len(needle),
                turn.get("start"),
                turn.get("end"),
            )
    # Fallback: choose the turn with the strongest token overlap and highlight it.
    needle_tokens = _tokens(evidence)
    best_index: Optional[int] = None
    best_score = 0.0
    for index, turn in enumerate(turns):
        turn_tokens = _tokens(str(turn.get("text") or ""))
        if not turn_tokens or not needle_tokens:
            continue
        score = len(turn_tokens & needle_tokens) / len(needle_tokens)
        if score > best_score:
            best_score = score
            best_index = index
    if best_index is not None and best_score > 0:
        turn = turns[best_index]
        text = str(turn.get("text") or "")
        return best_index, 0, len(text), turn.get("start"), turn.get("end")
    return None, None, None, None, None


def get_call_detail(con: sqlite3.Connection, call_id: str) -> Optional[dict[str, Any]]:
    """Return metadata, timestamped turns, verdicts, and evidence highlights."""
    row = con.execute(
        f"SELECT {', '.join(_CALL_COLUMNS)} FROM calls WHERE call_id = ?",
        (call_id,),
    ).fetchone()
    if row is None:
        return None
    metadata = _call_row_to_dict(row, _CALL_COLUMNS)
    transcript = con.execute(
        "SELECT turns_json, created_at FROM transcripts WHERE call_id = ?",
        (call_id,),
    ).fetchone()
    turns_raw: list[dict[str, Any]] = []
    transcript_created_at = None
    if transcript is not None:
        transcript_created_at = transcript[1]
        try:
            turns_raw = json.loads(transcript[0] or "[]")
        except (TypeError, ValueError):
            turns_raw = []
        if not isinstance(turns_raw, list):
            turns_raw = []

    turns: list[dict[str, Any]] = []
    for index, turn in enumerate(turns_raw):
        if not isinstance(turn, dict):
            turn = {}
        start = turn.get("start")
        end = turn.get("end")
        turns.append(
            {
                "index": index,
                "speaker": turn.get("speaker"),
                "text": turn.get("text") or "",
                "start": start,
                "end": end,
                "duration": max(0.0, float(end) - float(start))
                if isinstance(start, (int, float)) and isinstance(end, (int, float))
                else None,
                "asr_conf": turn.get("asr_conf"),
                "lang": turn.get("lang"),
                "lang_prob": turn.get("lang_prob"),
                "no_speech_prob": turn.get("no_speech_prob"),
                "compression_ratio": turn.get("compression_ratio"),
                "highlighted": False,
                "highlight": False,
                "highlights": [],
            }
        )

    verdict_rows = con.execute(
        "SELECT policy_id, policy_version, model, verdict, evidence, latency_ms, created_at "
        "FROM verdicts WHERE call_id = ? ORDER BY policy_id, policy_version",
        (call_id,),
    ).fetchall()
    verdicts: list[dict[str, Any]] = []
    for verdict_row in verdict_rows:
        policy_id, policy_version, model, verdict, evidence, latency_ms, created_at = verdict_row
        evidence_turn, char_start, char_end, time_start, time_end = _find_evidence_span(
            turns, evidence
        )
        item = {
            "policy_id": policy_id,
            "policy_version": int(policy_version),
            "model": model,
            "verdict": verdict,
            "evidence": evidence,
            "latency_ms": latency_ms,
            "created_at": created_at,
            "evidence_turn": evidence_turn,
            "evidence_start": char_start,
            "evidence_end": char_end,
            "evidence_char_start": char_start,
            "evidence_char_end": char_end,
            "evidence_time_start": time_start,
            "evidence_time_end": time_end,
            "evidence_span": [char_start, char_end],
            "highlight_start": char_start,
            "highlight_end": char_end,
            "highlighted": evidence_turn is not None,
        }
        verdicts.append(item)
        if evidence_turn is not None and 0 <= evidence_turn < len(turns):
            turns[evidence_turn]["highlighted"] = True
            turns[evidence_turn]["highlight"] = True
            turns[evidence_turn]["highlights"].append(
                {
                    "policy_id": policy_id,
                    "policy_version": int(policy_version),
                    "evidence": evidence,
                    "char_start": char_start,
                    "char_end": char_end,
                    "start": time_start,
                    "end": time_end,
                }
            )

    ledger_row = con.execute(
        "SELECT state, reason, updated_at FROM ledger WHERE call_id = ?",
        (call_id,),
    ).fetchone()
    ledger = (
        {"state": ledger_row[0], "reason": ledger_row[1], "updated_at": ledger_row[2]}
        if ledger_row
        else None
    )

    review_rows = con.execute(
        "SELECT item_id, reason, status, created_at FROM review_items "
        "WHERE call_id = ? ORDER BY item_id",
        (call_id,),
    ).fetchall()
    review_items = [
        {
            "item_id": item[0],
            "call_id": call_id,
            "reason": item[1],
            "status": item[2],
            "created_at": item[3],
        }
        for item in review_rows
    ]
    item_ids = [item["item_id"] for item in review_items]
    decisions: list[dict[str, Any]] = []
    if item_ids:
        placeholders = ",".join("?" for _ in item_ids)
        decision_rows = con.execute(
            "SELECT decision_id, item_id, reviewer, decision, note, decided_at "
            f"FROM review_decisions WHERE item_id IN ({placeholders}) "
            "ORDER BY decision_id",
            item_ids,
        ).fetchall()
        decisions = [
            {
                "decision_id": row[0],
                "item_id": row[1],
                "reviewer": row[2],
                "decision": row[3],
                "note": row[4],
                "decided_at": row[5],
            }
            for row in decision_rows
        ]

    return {
        "call_id": call_id,
        "metadata": metadata,
        "started_at": metadata.get("started_at"),
        "ended_at": metadata.get("ended_at"),
        "transcript_created_at": transcript_created_at,
        "ledger": ledger,
        "turns": turns,
        "verdicts": verdicts,
        "review_items": review_items,
        "review_decisions": decisions,
    }


def get_review_item(con: sqlite3.Connection, item_id: int) -> Optional[dict[str, Any]]:
    row = con.execute(
        "SELECT item_id, call_id, reason, status, created_at FROM review_items WHERE item_id = ?",
        (int(item_id),),
    ).fetchone()
    if row is None:
        return None
    item = {
        "item_id": row[0],
        "call_id": row[1],
        "reason": row[2],
        "status": row[3],
        "created_at": row[4],
    }
    detail = get_call_detail(con, item["call_id"])
    return {"item": item, **item, "call": detail, **(detail or {})}


def get_review_detail(con: sqlite3.Connection, item_id: int) -> Optional[dict[str, Any]]:
    return get_review_item(con, item_id)


# ------------------------------------------------------------------ decisions / metrics
def record_review_decision(
    con: sqlite3.Connection,
    item_id: int,
    reviewer: Optional[str] = None,
    decision: ReviewDecision | str = "",
    note: Optional[str] = None,
    *,
    reviewer_id: Optional[str] = None,
    decided_at: Optional[str] = None,
) -> dict[str, Any]:
    """Store a reviewer decision and mark the item DECIDED atomically."""
    reviewer = reviewer or reviewer_id
    if not reviewer:
        raise ValueError("reviewer is required")
    decision_value = _upper(decision)
    valid = {value.value for value in ReviewDecision}
    if decision_value not in valid:
        raise ValueError(f"invalid review decision: {decision!r}")
    item = con.execute(
        "SELECT item_id, call_id FROM review_items WHERE item_id = ?",
        (int(item_id),),
    ).fetchone()
    if item is None:
        raise KeyError(f"review item not found: {item_id}")
    ts = decided_at or now_iso()
    with con:
        cursor = con.execute(
            "INSERT INTO review_decisions (item_id, reviewer, decision, note, decided_at) "
            "VALUES (?,?,?,?,?)",
            (int(item_id), reviewer, decision_value, note, ts),
        )
        con.execute("UPDATE review_items SET status = ? WHERE item_id = ?", (DECIDED, int(item_id)))
    return {
        "decision_id": int(cursor.lastrowid),
        "item_id": int(item_id),
        "call_id": item[1],
        "reviewer": reviewer,
        "decision": decision_value,
        "note": note,
        "decided_at": ts,
        "status": DECIDED,
    }


record_decision = record_review_decision
submit_review_decision = record_review_decision


def _reviewer_filter(reviewer: Optional[str]) -> tuple[str, list[Any]]:
    if reviewer:
        return " AND rd.reviewer = ?", [reviewer]
    return "", []


def review_metrics(
    con: sqlite3.Connection,
    reviewer: Optional[str] = None,
) -> dict[str, Any]:
    """Return reviewer precision and false-positive summary statistics."""
    where, params = _reviewer_filter(reviewer)
    rows = con.execute(
        "SELECT rd.decision, ri.reason, rd.reviewer, COUNT(*) "
        "FROM review_decisions rd JOIN review_items ri ON ri.item_id = rd.item_id "
        f"WHERE 1=1{where} GROUP BY rd.decision, ri.reason, rd.reviewer",
        params,
    ).fetchall()
    by_decision: Counter[str] = Counter()
    by_reason: dict[str, Counter[str]] = defaultdict(Counter)
    by_reviewer: dict[str, Counter[str]] = defaultdict(Counter)
    for decision, reason, reviewer_name, count in rows:
        by_decision[str(decision)] += int(count)
        by_reason[str(reason)][str(decision)] += int(count)
        by_reviewer[str(reviewer_name)][str(decision)] += int(count)

    confirmed = by_decision.get("CONFIRM_VIOLATION", 0)
    false_positives = by_decision.get("FALSE_POSITIVE", 0)
    escalated = by_decision.get("ESCALATE", 0)
    total = sum(by_decision.values())
    precision_denominator = confirmed + false_positives
    precision = (confirmed / precision_denominator) if precision_denominator else 0.0
    false_positive_rate = (false_positives / total) if total else 0.0
    return {
        "reviewer": reviewer,
        "total_decisions": total,
        "confirmed_violations": confirmed,
        "confirmed_violation_count": confirmed,
        "false_positives": false_positives,
        "false_positive_count": false_positives,
        "escalated": escalated,
        "escalation_count": escalated,
        "precision": round(precision, 6),
        "precision_rate": round(precision, 6),
        "false_positive_rate": round(false_positive_rate, 6),
        "precision_defined": precision_denominator > 0,
        "by_decision": dict(by_decision),
        "by_reason": {reason: dict(counts) for reason, counts in by_reason.items()},
        "by_reviewer": {name: dict(counts) for name, counts in by_reviewer.items()},
    }


reviewer_precision = review_metrics
false_positive_summary = review_metrics


def precision_score(con: sqlite3.Connection, reviewer: Optional[str] = None) -> float:
    return float(review_metrics(con, reviewer)["precision"])


def false_positive_rate(con: sqlite3.Connection, reviewer: Optional[str] = None) -> float:
    return float(review_metrics(con, reviewer)["false_positive_rate"])


def reviewer_precision(con: sqlite3.Connection, reviewer: Optional[str] = None) -> float:
    return precision_score(con, reviewer)


# Compatibility aliases used by UI/service code.
get_review_queue = list_review_items
get_review_items = list_review_items
get_pending_reviews = list_pending_reviews
reviewer_precision_score = precision_score
reviewer_false_positive_rate = false_positive_rate
reviewer_summary = review_metrics
