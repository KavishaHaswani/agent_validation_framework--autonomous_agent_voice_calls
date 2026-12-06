import sqlite3

import pytest
from fastapi.testclient import TestClient

from auditor import db
from auditor.ingest import ingest_call
from auditor.reaudit import sync_policies


@pytest.fixture()
def ui_db(tmp_path, monkeypatch):
    path = tmp_path / "ui.db"
    monkeypatch.setenv("AUDITOR_DB", str(path))
    con = db.connect(str(path))
    db.init_schema(con)
    sync_policies(con)
    rec = {
        "call_id": "c_ui_1",
        "metadata": {
            "started_at": "2026-11-10T10:00:00",
            "language": "en",
            "lender": "Acme Finance",
            "campaign_id": "campaign",
        },
        "turns": [
            {
                "speaker": "agent",
                "text": "Hello, this is an automated assistant from Acme Finance.",
                "start": 0.0,
                "end": 5.0,
                "asr_conf": 0.95,
                "lang": "en",
                "lang_prob": 0.99,
                "no_speech_prob": 0.01,
                "compression_ratio": 1.5,
            },
            {
                "speaker": "agent",
                "text": "Pay 5000 now or we visit your house.",
                "start": 5.0,
                "end": 10.0,
                "asr_conf": 0.95,
                "lang": "en",
                "lang_prob": 0.99,
                "no_speech_prob": 0.01,
                "compression_ratio": 1.5,
            },
        ],
    }
    ingest_call(con, rec)
    con.execute(
        "INSERT INTO verdicts (call_id, policy_id, policy_version, model, verdict, evidence, created_at) "
        "VALUES (?,?,?,?,?,?,?)",
        (
            "c_ui_1",
            "no_threats",
            1,
            "rule-engine",
            "VIOLATION",
            "Pay 5000 now or we visit your house.",
            "2026-11-10T10:00:00",
        ),
    )
    con.execute(
        "INSERT INTO review_items (call_id, reason, status, created_at) VALUES (?,?,?,?)",
        ("c_ui_1", "VIOLATION", "OPEN", "2026-11-10T10:00:00"),
    )
    item_id = con.execute("SELECT item_id FROM review_items").fetchone()[0]
    con.commit()
    con.close()
    return path, int(item_id)


@pytest.fixture()
def client(ui_db):
    from ui.app import app

    return TestClient(app)


def test_root_redirects_to_review(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == "/review"


def test_reaudit_page_and_preview(client):
    response = client.get("/reaudit")
    assert response.status_code == 200
    assert "no_threats" in response.text
    assert "v1" in response.text

    response = client.post(
        "/reaudit/preview",
        data={"policies": "no_threats", "include_dependents": "0"},
        headers={"Accept": "application/json"},
    )
    assert response.status_code == 200
    assert response.json()["affected_calls"] == 0


def test_reaudit_run_creates_job_and_status_poll(client):
    response = client.post(
        "/reaudit/run",
        data={"policies": "no_threats", "include_dependents": "0"},
        headers={"Accept": "application/json"},
    )
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    status = client.get(f"/reaudit/jobs/{job_id}")
    assert status.status_code == 200
    assert status.json()["job_id"] == job_id
    assert status.json()["status"] in {"QUEUED", "RUNNING", "DONE", "FAILED"}


def test_review_queue_detail_highlight_and_decision(client, ui_db):
    _, item_id = ui_db
    response = client.get("/review?status=all")
    assert response.status_code == 200
    assert "VIOLATION" in response.text
    assert "c_ui_1" in response.text

    response = client.get(f"/review/{item_id}")
    assert response.status_code == 200
    assert "<mark>" in response.text
    assert "Pay 5000 now" in response.text

    response = client.post(
        f"/review/{item_id}/decide",
        data={"reviewer": "alice", "decision": "CONFIRM_VIOLATION", "note": "confirmed"},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert response.headers["location"] == f"/review/{item_id}"

    path, _ = ui_db
    con = sqlite3.connect(path)
    assert con.execute("SELECT status FROM review_items WHERE item_id = ?", (item_id,)).fetchone()[0] == "DECIDED"
    assert con.execute("SELECT decision FROM review_decisions WHERE item_id = ?", (item_id,)).fetchone()[0] == "CONFIRM_VIOLATION"
    con.close()
