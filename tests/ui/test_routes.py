"""FastAPI TestClient coverage for re-audit and review workflows."""
from __future__ import annotations

import sqlite3

import pytest
from fastapi.testclient import TestClient

from auditor import db
from auditor.ingest import ingest_call
from auditor.reaudit import sync_policies


def turn(text, speaker="agent", start=0.0, end=5.0):
    return {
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


def record(call_id, text="Hello, this is an automated assistant from Acme."):
    return {
        "call_id": call_id,
        "metadata": {"started_at": "2026-11-10T10:00:00", "language": "en", "lender": "Acme"},
        "turns": [turn(text), turn("Yes, speaking.", speaker="borrower", start=5, end=7)],
    }


@pytest.fixture()
def seeded(tmp_path, monkeypatch):
    path = tmp_path / "ui.db"
    monkeypatch.setenv("AUDITOR_DB", str(path))
    c = db.connect(str(path))
    db.init_schema(c)
    sync_policies(c)
    ingest_call(c, record("ui_call_1", "Hello, this is an automated assistant from Acme."))
    ingest_call(c, record("ui_call_2", "Pay 5000 now or we visit your house."))
    c.execute(
        "INSERT INTO verdicts (call_id, policy_id, policy_version, model, verdict, evidence, created_at) "
        "VALUES (?,?,?,?,?,?,?)",
        ("ui_call_2", "no_threats", 1, "rule-engine", "VIOLATION", "Pay 5000 now or we visit your house.", "2026-11-10T10:00:00"),
    )
    c.execute(
        "INSERT INTO review_items (call_id, reason, status, created_at) VALUES (?,?,?,?)",
        ("ui_call_2", "VIOLATION", "OPEN", "2026-11-10T10:00:00"),
    )
    item_id = int(c.execute("SELECT item_id FROM review_items").fetchone()[0])
    c.commit()
    c.close()
    return path, item_id


@pytest.fixture()
def client(seeded):
    from ui.app import app

    return TestClient(app)


def test_reaudit_page_and_preview(client):
    assert client.get("/reaudit").status_code == 200
    response = client.post(
        "/reaudit/preview",
        data={"policies": "no_threats", "include_dependents": "0"},
        headers={"Accept": "application/json"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["affected_calls"] >= 1
    assert "estimated_llm_calls" in payload


def test_reaudit_job_start_and_polling(client):
    response = client.post(
        "/reaudit/run",
        data={"policies": "no_threats", "include_dependents": "0"},
        headers={"Accept": "application/json"},
    )
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    status = client.get(f"/reaudit/jobs/{job_id}")
    assert status.status_code == 200
    payload = status.json()
    assert payload["job_id"] == job_id
    assert payload["status"] in {"QUEUED", "RUNNING", "DONE", "FAILED"}
    assert 0.0 <= payload["percent"] <= 100.0


def test_review_queue_filtering(client):
    response = client.get("/review?status=OPEN&reason=VIOLATION")
    assert response.status_code == 200
    assert "ui_call_2" in response.text
    assert "ui_call_1" not in response.text

    response = client.get("/review?status=all&q=ui_call_2")
    assert response.status_code == 200
    assert "ui_call_2" in response.text


def test_review_detail_highlights_evidence(client, seeded):
    _, item_id = seeded
    response = client.get(f"/review/{item_id}")
    assert response.status_code == 200
    assert "<mark>" in response.text
    assert "Pay 5000 now or we visit your house." in response.text
    assert "CONFIRM_VIOLATION" in response.text
    assert "FALSE_POSITIVE" in response.text
    assert "ESCALATE" in response.text


@pytest.mark.parametrize("decision", ["CONFIRM_VIOLATION", "FALSE_POSITIVE", "ESCALATE"])
def test_submit_each_review_decision(client, seeded, decision):
    path, item_id = seeded
    response = client.post(
        f"/review/{item_id}/decide",
        data={"reviewer": "tester", "decision": decision, "note": "test decision"},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert response.headers["location"] == f"/review/{item_id}"

    c = sqlite3.connect(path)
    assert c.execute("SELECT status FROM review_items WHERE item_id=?", (item_id,)).fetchone()[0] == "DECIDED"
    assert c.execute("SELECT decision FROM review_decisions WHERE item_id=?", (item_id,)).fetchone()[0] == decision
    c.close()
