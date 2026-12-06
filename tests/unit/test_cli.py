"""Smoke tests for the CLI subcommands and summary report."""
from __future__ import annotations

import json

from auditor import cli, db
from auditor.ingest import ingest_call
from auditor.reaudit import sync_policies


def _con(path):
    con = db.connect(str(path))
    db.init_schema(con)
    return con


def _record(call_id="c1"):
    return {
        "call_id": call_id,
        "metadata": {"started_at": "2026-11-10T10:00:00", "language": "en", "lender": "Acme"},
        "turns": [
            {
                "speaker": "agent",
                "text": "Hello, this is an automated assistant from Acme. Please pay rupees 4000.",
                "start": 0,
                "end": 6,
                "asr_conf": 0.95,
                "lang": "en",
                "lang_prob": 0.99,
                "no_speech_prob": 0.01,
                "compression_ratio": 1.5,
            }
        ],
    }


def test_parser_has_all_documented_commands():
    parser = cli.build_parser()
    subparsers = next(
        action for action in parser._actions if getattr(action, "choices", None)
    )
    assert set(subparsers.choices) == {
        "run",
        "seed",
        "audit",
        "reaudit",
        "replay-dlq",
        "reconcile",
        "purge",
        "loadtest",
        "eval",
        "ui",
    }


def test_purge_cli_dry_run(tmp_path, capsys):
    path = tmp_path / "auditor.db"
    con = _con(path)
    con.execute(
        "INSERT INTO calls (call_id, started_at, language, source) VALUES (?,?,?,?)",
        ("old", "2025-01-01T10:00:00", "en", "synthetic"),
    )
    con.execute(
        "INSERT INTO transcripts (call_id, turns_json, created_at) VALUES (?,?,?)",
        ("old", "[]", "2025-01-01T10:00:00"),
    )
    con.execute(
        "INSERT INTO ledger (call_id, state, reason, updated_at) VALUES (?,?,?,?)",
        ("old", "AUDITED", None, "2025-01-01T10:00:00"),
    )
    con.commit()
    con.close()
    code = cli.main(
        ["purge", "--db", str(path), "--dry-run", "--as-of", "2026-12-06T00:00:00"]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "would purge" in out
    assert "transcripts=1" in out


def test_reaudit_cli_dry_run(tmp_path, capsys):
    path = tmp_path / "auditor.db"
    con = _con(path)
    sync_policies(con)
    ingest_call(con, _record())
    con.close()
    code = cli.main(
        ["reaudit", "--db", str(path), "--policy", "no_threats", "--dry-run"]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "re-audit preview" in out
    assert "calls=1" in out
    assert "no_threats" in out


def test_run_cli_prints_summary_and_audits(tmp_path, capsys):
    path = tmp_path / "auditor.db"
    con = _con(path)
    ingest_call(con, _record())
    con.close()
    code = cli.main(
        ["run", "--db", str(path), "--client", "heuristic", "--limit", "1"]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "audited 1 call" in out
    assert "=== Audit summary ===" in out
    assert "ledger:" in out
    assert "review queue:" in out
    assert "reconciliation:" in out


def test_reconcile_cli_json(tmp_path, capsys):
    path = tmp_path / "auditor.db"
    con = _con(path)
    ingest_call(con, _record())
    con.close()
    code = cli.main(["reconcile", "--db", str(path), "--json"])
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_calls"] == 1
    assert payload["non_terminal_count"] == 1


def test_run_cli_json_is_pure_json(tmp_path, capsys):
    path = tmp_path / "auditor.db"
    con = _con(path)
    ingest_call(con, _record())
    con.close()
    code = cli.main(
        ["run", "--db", str(path), "--client", "heuristic", "--limit", "1", "--json"]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["calls"] == 1
    assert payload["terminal_calls"] == 1
    assert "clear_pass_miss_rate" in payload


def test_audit_cli_json_with_no_calls(tmp_path, capsys):
    path = tmp_path / "auditor.db"
    con = _con(path)
    con.close()
    code = cli.main(["audit", "--db", str(path), "--client", "heuristic", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"audited": 0, "failed": 0, "outcomes": []}
