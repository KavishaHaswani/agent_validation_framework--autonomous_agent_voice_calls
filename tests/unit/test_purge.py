"""Tests for retention loading, hold rules, dry-run, and purge execution."""
from __future__ import annotations

import sqlite3

import pytest

from auditor import db
from auditor.purge import load_retention_config, purge_expired


def _con():
    con = db.connect(":memory:")
    db.init_schema(con)
    return con


def _config():
    return {
        "defaults": {
            "transcripts_days": 30,
            "verdicts_days": 60,
            "flagged_calls_days": 365,
            "hold_while_review_open": True,
            "hold_dlq_unresolved": True,
        },
        "flagged_criteria": {
            "ledger_states": ["PARTIAL", "UNAUDITABLE", "FAILED"],
            "verdict_values": ["VIOLATION", "UNPROVABLE", "UNINTELLIGIBLE"],
            "review_decisions": ["CONFIRM_VIOLATION", "ESCALATE"],
        },
        "policy_overrides": {
            "no_threats": {"verdicts_days": 90, "transcripts_days": 45}
        },
        "legal_holds": {"call_ids": ["legal"], "campaign_ids": [], "org_ids": []},
    }


def _add_call(con, call_id, started_at, state="AUDITED", verdict="PASS", policy="no_threats"):
    con.execute(
        "INSERT INTO calls (call_id, started_at, language, source) VALUES (?,?,?,?)",
        (call_id, started_at, "en", "synthetic"),
    )
    con.execute(
        "INSERT INTO transcripts (call_id, turns_json, created_at) VALUES (?,?,?)",
        (call_id, "[]", started_at),
    )
    con.execute(
        "INSERT INTO ledger (call_id, state, reason, updated_at) VALUES (?,?,?,?)",
        (call_id, state, None, started_at),
    )
    con.execute(
        "INSERT INTO verdicts "
        "(call_id, policy_id, policy_version, model, verdict, evidence, created_at) "
        "VALUES (?,?,?,?,?,?,?)",
        (call_id, policy, 1, "rule-engine", verdict, None, started_at),
    )


def _seed(con):
    con.execute(
        "INSERT INTO policies (policy_id, version, type, text, active_from) "
        "VALUES ('no_threats', 1, 'local', 'x', '2026-01-01')"
    )
    _add_call(con, "old_pass", "2025-01-01T10:00:00")
    _add_call(con, "old_violation", "2025-01-01T10:00:00", verdict="VIOLATION")
    _add_call(con, "recent_flagged", "2026-11-01T10:00:00", state="PARTIAL")
    _add_call(con, "open_review", "2025-01-01T10:00:00")
    _add_call(con, "legal", "2025-01-01T10:00:00")
    _add_call(con, "dlq", "2025-01-01T10:00:00")
    _add_call(con, "recent", "2026-11-01T10:00:00")
    con.execute(
        "INSERT INTO review_items (call_id, reason, status, created_at) VALUES (?,?,?,?)",
        ("open_review", "VIOLATION", "OPEN", "2025-01-01T10:00:00"),
    )
    con.execute(
        "INSERT INTO dlq_items (call_id, attempt_count, replay_count, first_failed_at, last_failed_at, status) "
        "VALUES (?,?,?,?,?,?)",
        ("dlq", 1, 0, "2025-01-01T10:00:00", "2025-01-01T10:00:00", "PENDING"),
    )


def test_load_retention_config_has_defaults_and_overrides():
    cfg = load_retention_config()
    assert cfg["defaults"]["transcripts_days"] == 90
    assert cfg["policy_overrides"]["no_threats"]["verdicts_days"] == 1095


def test_purge_dry_run_counts_without_deleting():
    con = _con()
    _seed(con)
    before = (
        con.execute("SELECT COUNT(*) FROM transcripts").fetchone()[0],
        con.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0],
    )
    result = purge_expired(con, as_of="2026-12-06T00:00:00", dry_run=True, config=_config())
    assert result["dry_run"] is True
    assert result["transcripts_deleted"] >= 2
    assert result["verdicts_deleted"] >= 2
    assert "FLAGGED_RETENTION" in result["held_reason_counts"]
    assert "OPEN_REVIEW" in result["held_reason_counts"]
    assert "LEGAL_HOLD" in result["held_reason_counts"]
    assert "DLQ_UNRESOLVED" in result["held_reason_counts"]
    after = (
        con.execute("SELECT COUNT(*) FROM transcripts").fetchone()[0],
        con.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0],
    )
    assert before == after


def test_purge_deletes_expired_rows_and_preserves_ledger_and_trigger():
    con = _con()
    _seed(con)
    result = purge_expired(con, as_of="2026-12-06T00:00:00", config=_config())
    assert result["dry_run"] is False
    assert result["transcripts_deleted"] == 2
    assert result["verdicts_deleted"] == 2
    assert con.execute("SELECT COUNT(*) FROM transcripts WHERE call_id='old_pass'").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM verdicts WHERE call_id='old_pass'").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM transcripts WHERE call_id='recent'").fetchone()[0] == 1
    assert con.execute("SELECT COUNT(*) FROM ledger").fetchone()[0] == 7
    with pytest.raises(sqlite3.DatabaseError):
        con.execute("UPDATE transcripts SET turns_json='[]' WHERE call_id='recent'")


def test_purge_holds_flagged_call_until_flagged_window_expires():
    con = _con()
    _seed(con)
    result = purge_expired(con, as_of="2026-12-06T00:00:00", config=_config())
    assert "recent_flagged" in result["held_call_ids"]
    # The older violation is past the 365-day flagged window and can expire.
    assert "old_violation" not in result["held_call_ids"]
    assert con.execute(
        "SELECT COUNT(*) FROM transcripts WHERE call_id='recent_flagged'"
    ).fetchone()[0] == 1


def test_purge_accepts_flat_custom_config():
    con = _con()
    _seed(con)
    result = purge_expired(
        con,
        as_of="2026-12-06T00:00:00",
        dry_run=True,
        config={
            "transcripts_days": 30,
            "verdicts_days": 60,
            "flagged_calls_days": 365,
            "hold_while_review_open": True,
            "hold_dlq_unresolved": True,
        },
    )
    assert result["dry_run"] is True
    assert result["transcripts_deleted"] >= 2
    assert "OPEN_REVIEW" in result["held_reason_counts"]
    assert "DLQ_UNRESOLVED" in result["held_reason_counts"]
