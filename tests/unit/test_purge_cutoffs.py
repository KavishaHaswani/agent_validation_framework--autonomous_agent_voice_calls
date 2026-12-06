"""Retention cutoff boundaries and flagged-call preservation."""
from __future__ import annotations

from auditor import db
from auditor.purge import purge_expired


def con():
    c = db.connect(":memory:")
    db.init_schema(c)
    return c


def config():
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
        "policy_overrides": {},
        "legal_holds": {"call_ids": ["legal"], "campaign_ids": [], "org_ids": []},
    }


def add(c, call_id, started_at, *, state="AUDITED", verdict="PASS", created_at=None):
    created_at = created_at or started_at
    c.execute(
        "INSERT INTO calls (call_id, started_at, language, source) VALUES (?,?,?,?)",
        (call_id, started_at, "en", "synthetic"),
    )
    c.execute(
        "INSERT INTO transcripts (call_id, turns_json, created_at) VALUES (?,?,?)",
        (call_id, "[]", created_at),
    )
    c.execute(
        "INSERT INTO ledger (call_id, state, reason, updated_at) VALUES (?,?,?,?)",
        (call_id, state, None, created_at),
    )
    c.execute(
        "INSERT INTO verdicts (call_id, policy_id, policy_version, model, verdict, evidence, created_at) "
        "VALUES (?,?,?,?,?,?,?)",
        (call_id, "no_threats", 1, "rule-engine", verdict, None, created_at),
    )


def seed(c):
    c.execute(
        "INSERT INTO policies (policy_id, version, type, text, active_from) "
        "VALUES ('no_threats', 1, 'local', 'x', '2026-01-01')"
    )
    add(c, "older_than_cutoff", "2026-11-05T10:00:00")
    add(c, "exact_cutoff", "2026-11-06T10:00:00")
    add(c, "recent_flagged", "2026-11-01T10:00:00", state="PARTIAL")
    add(c, "old_violation", "2024-01-01T10:00:00", verdict="VIOLATION")
    add(c, "open_review", "2025-01-01T10:00:00")
    add(c, "legal", "2025-01-01T10:00:00")
    add(c, "dlq", "2025-01-01T10:00:00")
    c.execute(
        "INSERT INTO review_items (call_id, reason, status, created_at) VALUES (?,?,?,?)",
        ("open_review", "VIOLATION", "OPEN", "2025-01-01T10:00:00"),
    )
    c.execute(
        "INSERT INTO dlq_items (call_id, attempt_count, replay_count, first_failed_at, last_failed_at, status) "
        "VALUES (?,?,?,?,?,?)",
        ("dlq", 1, 0, "2025-01-01T10:00:00", "2025-01-01T10:00:00", "PENDING"),
    )
    c.commit()


def test_exact_cutoff_is_retained_and_older_rows_are_purged():
    c = con()
    seed(c)
    result = purge_expired(c, as_of="2026-12-06T00:00:00", config=config())

    assert "older_than_cutoff" in result["transcript_call_ids"]
    assert "exact_cutoff" not in result["transcript_call_ids"]
    assert c.execute("SELECT COUNT(*) FROM transcripts WHERE call_id='older_than_cutoff'").fetchone()[0] == 0
    assert c.execute("SELECT COUNT(*) FROM transcripts WHERE call_id='exact_cutoff'").fetchone()[0] == 1
    # Verdicts have their own 60-day cutoff: 31 days is still retained.
    assert c.execute("SELECT COUNT(*) FROM verdicts WHERE call_id='older_than_cutoff'").fetchone()[0] == 1
    assert c.execute("SELECT COUNT(*) FROM verdicts WHERE call_id='exact_cutoff'").fetchone()[0] == 1


def test_flagged_recent_call_is_preserved_but_old_flagged_call_is_not():
    c = con()
    seed(c)
    result = purge_expired(c, as_of="2026-12-06T00:00:00", config=config())

    assert "recent_flagged" in result["held_call_ids"]
    assert "FLAGGED_RETENTION" in result["held_reasons"]["recent_flagged"]
    assert c.execute("SELECT COUNT(*) FROM transcripts WHERE call_id='recent_flagged'").fetchone()[0] == 1
    assert c.execute("SELECT COUNT(*) FROM verdicts WHERE call_id='recent_flagged'").fetchone()[0] == 1

    # The old violation is outside the 365-day flagged window, so it can expire.
    assert "old_violation" not in result["held_call_ids"]
    assert c.execute("SELECT COUNT(*) FROM transcripts WHERE call_id='old_violation'").fetchone()[0] == 0
    assert c.execute("SELECT COUNT(*) FROM verdicts WHERE call_id='old_violation'").fetchone()[0] == 0


def test_open_review_legal_hold_and_unresolved_dlq_are_preserved():
    c = con()
    seed(c)
    result = purge_expired(c, as_of="2026-12-06T00:00:00", config=config())
    assert "OPEN_REVIEW" in result["held_reasons"]["open_review"]
    assert "LEGAL_HOLD" in result["held_reasons"]["legal"]
    assert "DLQ_UNRESOLVED" in result["held_reasons"]["dlq"]
    for call_id in ("open_review", "legal", "dlq"):
        assert c.execute("SELECT COUNT(*) FROM transcripts WHERE call_id=?", (call_id,)).fetchone()[0] == 1


def test_dry_run_reports_same_cutoffs_without_deleting():
    c = con()
    seed(c)
    before = (
        c.execute("SELECT COUNT(*) FROM transcripts").fetchone()[0],
        c.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0],
    )
    result = purge_expired(c, as_of="2026-12-06T00:00:00", dry_run=True, config=config())
    after = (
        c.execute("SELECT COUNT(*) FROM transcripts").fetchone()[0],
        c.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0],
    )
    assert result["dry_run"] is True
    assert result["transcripts_deleted"] == 2
    assert result["verdicts_deleted"] == 1
    assert before == after
