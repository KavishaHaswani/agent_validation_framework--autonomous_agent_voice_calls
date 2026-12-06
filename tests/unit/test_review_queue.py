"""Tests for review queue joins, call detail highlights, decisions, and metrics."""
from __future__ import annotations

import json

import pytest

from auditor import db
from auditor.review_queue import (
    get_call_detail,
    get_review_item,
    list_pending_reviews,
    list_review_items,
    record_review_decision,
    review_metrics,
    review_queue_summary,
)


def _con():
    con = db.connect(":memory:")
    db.init_schema(con)
    return con


def _seed(con):
    con.execute(
        "INSERT INTO policies (policy_id, version, type, text, active_from) "
        "VALUES ('no_threats', 1, 'local', 'no threats', '2026-01-01')"
    )
    con.execute(
        "INSERT INTO calls (call_id, started_at, language, source) VALUES (?,?,?,?)",
        ("c1", "2026-11-10T10:00:00", "en", "synthetic"),
    )
    turns = [
        {"speaker": "agent", "text": "Pay 5000 now or we visit your house", "start": 0, "end": 4},
        {"speaker": "borrower", "text": "Please don't", "start": 4, "end": 6},
    ]
    con.execute(
        "INSERT INTO transcripts (call_id, turns_json, created_at) VALUES (?,?,?)",
        ("c1", json.dumps(turns), "2026-11-10T10:01:00"),
    )
    con.execute(
        "INSERT INTO ledger (call_id, state, reason, updated_at) VALUES (?,?,?,?)",
        ("c1", "AUDITED", None, "2026-11-10T10:02:00"),
    )
    con.execute(
        "INSERT INTO verdicts "
        "(call_id, policy_id, policy_version, model, verdict, evidence, created_at) "
        "VALUES (?,?,?,?,?,?,?)",
        ("c1", "no_threats", 1, "rule-engine", "VIOLATION", "Pay 5000 now or we visit your house", "2026-11-10T10:02:00"),
    )
    con.execute(
        "INSERT INTO review_items (call_id, reason, status, created_at) VALUES (?,?,?,?)",
        ("c1", "VIOLATION", "OPEN", "2026-11-10T10:02:00"),
    )


def test_list_review_items_joins_call_ledger_and_verdicts():
    con = _con()
    _seed(con)
    items = list_review_items(con, status="OPEN", reason="VIOLATION")
    assert len(items) == 1
    item = items[0]
    assert item["call_id"] == "c1"
    assert item["ledger_state"] == "AUDITED"
    assert item["verdict_count"] == 1
    assert item["violation_count"] == 1
    assert list_review_items(con, status="DECIDED") == []
    assert list_pending_reviews(con)[0]["item_id"] == item["item_id"]


def test_get_call_detail_highlights_evidence_turn_and_span():
    con = _con()
    _seed(con)
    detail = get_call_detail(con, "c1")
    assert detail["metadata"]["call_id"] == "c1"
    assert detail["ledger"]["state"] == "AUDITED"
    assert detail["turns"][0]["highlighted"] is True
    assert detail["turns"][0]["highlights"][0]["policy_id"] == "no_threats"
    verdict = detail["verdicts"][0]
    assert verdict["evidence_turn"] == 0
    assert verdict["evidence_start"] == 0
    assert verdict["evidence_end"] == len("Pay 5000 now or we visit your house")
    assert verdict["evidence_time_start"] == 0
    assert verdict["evidence_time_end"] == 4

    item = list_review_items(con)[0]
    wrapped = get_review_item(con, item["item_id"])
    assert wrapped["item"]["item_id"] == item["item_id"]
    assert wrapped["turns"][0]["highlighted"] is True


def test_record_review_decision_updates_status_and_metrics():
    con = _con()
    _seed(con)
    item = list_review_items(con)[0]
    decision = record_review_decision(
        con, item["item_id"], "alice", "CONFIRM_VIOLATION", "confirmed threat"
    )
    assert decision["decision"] == "CONFIRM_VIOLATION"
    assert con.execute(
        "SELECT status FROM review_items WHERE item_id=?", (item["item_id"],)
    ).fetchone()[0] == "DECIDED"
    assert con.execute("SELECT COUNT(*) FROM review_decisions").fetchone()[0] == 1

    metrics = review_metrics(con)
    assert metrics["total_decisions"] == 1
    assert metrics["confirmed_violations"] == 1
    assert metrics["precision"] == 1.0
    assert metrics["false_positive_rate"] == 0.0
    assert metrics["by_reviewer"]["alice"]["CONFIRM_VIOLATION"] == 1
    assert review_queue_summary(con)["decided"] == 1


def test_false_positive_metrics_and_invalid_decision():
    con = _con()
    _seed(con)
    item = list_review_items(con)[0]
    record_review_decision(con, item["item_id"], "bob", "FALSE_POSITIVE", "not a threat")
    metrics = review_metrics(con, "bob")
    assert metrics["false_positives"] == 1
    assert metrics["precision"] == 0.0
    assert metrics["false_positive_rate"] == 1.0
    with pytest.raises(ValueError):
        record_review_decision(con, item["item_id"], "bob", "MAYBE")


def test_reviewer_id_alias_call_filter_and_precision_helpers():
    from auditor.review_queue import (
        false_positive_rate,
        precision_score,
        reviewer_precision,
        reviewer_summary,
    )

    con = _con()
    _seed(con)
    item = list_review_items(con, call_id="c1")[0]
    decision = record_review_decision(
        con, item["item_id"], reviewer_id="carol", decision="CONFIRM_VIOLATION"
    )
    assert decision["reviewer"] == "carol"
    assert list_pending_reviews(con, call_id="c1") == []
    assert precision_score(con, "carol") == 1.0
    assert reviewer_precision(con, "carol") == 1.0
    assert false_positive_rate(con, "carol") == 0.0
    assert reviewer_summary(con, "carol")["confirmed_violations"] == 1
