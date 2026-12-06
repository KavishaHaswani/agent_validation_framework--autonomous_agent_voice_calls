"""Unit tests for strict call validation and idempotent ingestion."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from auditor import db, ingest
from auditor.models import LedgerState

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "data" / "sample"


def _make_con():
    con = db.connect(":memory:")
    db.init_schema(con)
    return con


def _valid_record(call_id: str = "c_test_1"):
    return {
        "call_id": call_id,
        "metadata": {
            "campaign_id": "emi_overdue_nov",
            "bot_version": "1.5.0",
            "started_at": "2026-11-10T11:00:00",
            "ended_at": "2026-11-10T11:01:00",
            "language": "en",
            "disposition": "answered",
        },
        "turns": [
            {
                "speaker": "agent",
                "text": "Hello, this is Asha, an automated assistant.",
                "start": 0.0,
                "end": 3.5,
                "asr_conf": 0.95,
                "lang": "en",
                "lang_prob": 0.99,
                "no_speech_prob": 0.02,
                "compression_ratio": 1.6,
            }
        ],
        "labels": {"case": "clean", "expected_terminal": "AUDITED"},
    }


def test_validate_record_accepts_valid_payload():
    assert ingest.validate_record(_valid_record()) is None


@pytest.mark.parametrize(
    "mutator,expected_prefix",
    [
        (lambda r: r.update({"call_id": ""}), "VALIDATION:missing_call_id"),
        (lambda r: r.update({"metadata": "bad"}), "VALIDATION:invalid_metadata"),
        (lambda r: r["metadata"].pop("started_at"), "VALIDATION:missing_started_at"),
        (lambda r: r["metadata"].update({"started_at": "not-a-date"}), "VALIDATION:invalid_started_at"),
        (lambda r: r.pop("turns"), "VALIDATION:missing_turns"),
        (lambda r: r.update({"turns": ["bad"]}), "VALIDATION:invalid_turn"),
        (lambda r: r["turns"][0].update({"speaker": "supervisor"}), "VALIDATION:unknown_speaker"),
        (lambda r: r["turns"][0].update({"text": 123}), "VALIDATION:missing_text"),
        (lambda r: r["turns"][0].update({"start": 4.0, "end": 4.0}), "VALIDATION:end_before_start"),
        (lambda r: r["turns"][0].update({"start": -1.0, "end": 1.0}), "VALIDATION:end_before_start"),
        (
            lambda r: r["turns"].append({"speaker": "borrower", "text": "hi", "start": 2.0, "end": 3.0}),
            "VALIDATION:out_of_order",
        ),
        (lambda r: r["turns"][0].update({"asr_conf": 1.5}), "VALIDATION:invalid_asr_conf"),
        (lambda r: r["turns"][0].update({"lang_prob": -0.1}), "VALIDATION:invalid_lang_prob"),
        (lambda r: r["turns"][0].update({"no_speech_prob": 1.1}), "VALIDATION:invalid_no_speech_prob"),
        (lambda r: r["turns"][0].update({"compression_ratio": 0.0}), "VALIDATION:invalid_compression_ratio"),
    ],
)
def test_validate_record_rejects_malformed_inputs(mutator, expected_prefix: str):
    rec = _valid_record()
    mutator(rec)
    assert ingest.validate_record(rec) == expected_prefix


def test_ingest_call_atomic_success_and_strips_labels():
    con = _make_con()
    res = ingest.ingest_call(con, _valid_record("c_ok"), ts="2026-12-06T09:00:00")

    assert res.status == "new"
    assert res.ledger_state == LedgerState.RECEIVED
    assert con.execute("SELECT COUNT(*) FROM calls").fetchone()[0] == 1
    turns_json = con.execute("SELECT turns_json FROM transcripts WHERE call_id='c_ok'").fetchone()[0]
    assert "expected_terminal" not in turns_json


def test_ingest_empty_turns_marks_unauditable_no_content():
    con = _make_con()
    rec = _valid_record("c_empty")
    rec["turns"] = []
    res = ingest.ingest_call(con, rec, ts="2026-12-06T09:00:00")

    assert res.status == "unauditable"
    assert res.ledger_state == LedgerState.UNAUDITABLE
    assert res.reason == "NO_CONTENT"
    assert con.execute("SELECT COUNT(*) FROM transcripts WHERE call_id='c_empty'").fetchone()[0] == 0


def test_ingest_edge_inputs_all_fail_validation():
    con = _make_con()
    results = ingest.ingest_jsonl(con, SAMPLE_DIR / "edge_inputs.jsonl", ts="2026-12-06T09:00:00")
    assert len(results) == 5
    assert all(r.ledger_state == LedgerState.FAILED and r.reason.startswith("VALIDATION:") for r in results)


def test_idempotent_redelivery_and_conflict_detection():
    con = _make_con()
    dev_recs = [
        json.loads(line)
        for line in (SAMPLE_DIR / "dev.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_id = {r["call_id"]: r for r in dev_recs}
    for rec in dev_recs:
        ingest.ingest_call(con, rec, ts="2026-12-06T09:00:00")

    redeliveries = json.loads((SAMPLE_DIR / "redeliveries.json").read_text(encoding="utf-8"))["dev"]
    for cid in redeliveries:
        res = ingest.ingest_call(con, by_id[cid], ts="2026-12-06T09:05:00")
        assert res.status == "redelivery"
    assert con.execute("SELECT COUNT(*) FROM calls").fetchone()[0] == len(dev_recs)

    # Identical redelivery of a FAILED edge record is also a no-op
    edge0 = json.loads((SAMPLE_DIR / "edge_inputs.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert ingest.ingest_call(con, edge0).status == "failed"
    assert ingest.ingest_call(con, edge0).status == "redelivery"

    # Conflicting turn or metadata must raise RedeliveryConflictError without modifying DB
    tampered = json.loads(json.dumps(by_id[redeliveries[0]]))
    tampered["turns"][0]["text"] = "MODIFIED"
    with pytest.raises(ingest.RedeliveryConflictError):
        ingest.ingest_call(con, tampered)

    stored_text = json.loads(
        con.execute("SELECT turns_json FROM transcripts WHERE call_id=?", (redeliveries[0],)).fetchone()[0]
    )[0]["text"]
    assert stored_text != "MODIFIED"


def test_ingest_errors_emit_logs(caplog):
    con = _make_con()
    with caplog.at_level(logging.WARNING, logger="auditor.ingest"):
        with pytest.raises(ingest.IngestError):
            ingest.ingest_call(con, {"metadata": {}})
        ingest.ingest_call(con, {"call_id": "bad_1", "metadata": {"started_at": "2026-11-01T10:00:00"}})

    assert "IngestError:" in caplog.text
    assert "VALIDATION:missing_turns" in caplog.text
