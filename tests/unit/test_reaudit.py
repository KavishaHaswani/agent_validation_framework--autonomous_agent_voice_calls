"""Tests for policy sync, dependency closure, preview, and re-audit jobs."""
from __future__ import annotations

import asyncio

import pytest

from auditor import db
from auditor.audit import AuditConfig
from auditor.ingest import ingest_call
from auditor.llm_client import HeuristicMockLLMClient
from auditor.reaudit import (
    PolicyDependencyCycleError,
    UnknownPolicyError,
    dependent_closure,
    preview_reaudit,
    run_reaudit,
    run_reaudit_async,
    sync_policies,
)


def _con():
    con = db.connect(":memory:")
    db.init_schema(con)
    return con


def _add_call(con, call_id, started_at="2026-11-10T10:00:00"):
    con.execute(
        "INSERT INTO calls (call_id, started_at, language, source) VALUES (?,?,?,?)",
        (call_id, started_at, "en", "synthetic"),
    )
    con.execute(
        "INSERT INTO ledger (call_id, state, reason, updated_at) VALUES (?,?,?,?)",
        (call_id, "AUDITED", None, started_at),
    )


def _add_verdict(con, call_id, policy_id, version=1, verdict="PASS"):
    con.execute(
        "INSERT INTO verdicts "
        "(call_id, policy_id, policy_version, model, verdict, evidence, created_at) "
        "VALUES (?,?,?,?,?,?,?)",
        (call_id, policy_id, version, "rule-engine", verdict, None, "2026-11-10T10:00:00"),
    )


def _turn(text, speaker="agent", start=0.0, end=5.0):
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


def _record(call_id, started_at="2026-11-10T10:00:00"):
    return {
        "call_id": call_id,
        "metadata": {
            "started_at": started_at,
            "language": "en",
            "lender": "Acme",
        },
        "turns": [
            _turn("Hello, this is an automated assistant from Acme."),
            _turn("Please pay rupees 4000 by Friday.", start=5, end=10),
        ],
    }


def test_sync_policies_rejects_cycle_and_unknown_policy(tmp_path):
    con = _con()
    policies = tmp_path / "policies.yaml"
    policies.write_text(
        """
policies:
  - id: a
    version: 1
    type: local
    text: a
    active_from: '2026-01-01'
  - id: b
    version: 1
    type: local
    text: b
    active_from: '2026-01-01'
""",
        encoding="utf-8",
    )
    cycle = tmp_path / "cycle.yaml"
    cycle.write_text(
        "dependencies:\n  - policy: a\n    depends_on: [b]\n  - policy: b\n    depends_on: [a]\n",
        encoding="utf-8",
    )
    with pytest.raises(PolicyDependencyCycleError):
        sync_policies(con, policies, cycle)

    unknown = tmp_path / "unknown.yaml"
    unknown.write_text(
        "dependencies:\n  - policy: a\n    depends_on: [missing]\n",
        encoding="utf-8",
    )
    with pytest.raises(UnknownPolicyError):
        sync_policies(con, policies, unknown)


def test_sync_policies_is_idempotent_and_loads_edges():
    con = _con()
    first = sync_policies(con)
    second = sync_policies(con)
    assert first.policy_count == 8
    assert second.policy_count == 8
    assert con.execute("SELECT COUNT(*) FROM policies").fetchone()[0] == 8
    assert con.execute("SELECT COUNT(*) FROM policy_deps").fetchone()[0] == 2
    assert second.dependencies["consistent_terms"] == {"no_false_promises"}


def test_dependent_closure_follows_reverse_edges_transitively():
    graph = {
        "consistent_terms": {"no_false_promises"},
        "audit_meta": {"consistent_terms"},
        "third_party_disclosure": {"pii_leak"},
    }
    assert dependent_closure(["no_false_promises"], graph) == [
        "no_false_promises",
        "consistent_terms",
        "audit_meta",
    ]
    assert dependent_closure(["no_false_promises"], graph, False) == ["no_false_promises"]


def test_preview_selects_missing_pairs_and_bumps_dependents_without_mutation():
    con = _con()
    sync_policies(con)
    _add_call(con, "c1", "2026-11-10T10:00:00")
    _add_call(con, "c2", "2026-11-20T10:00:00")
    _add_call(con, "outside", "2026-12-10T10:00:00")
    _add_verdict(con, "c1", "no_false_promises")
    _add_verdict(con, "c1", "consistent_terms")

    preview = preview_reaudit(
        con,
        ["no_false_promises"],
        since="2026-11-01",
        until="2026-11-30",
    )

    assert preview.affected_policies == ["no_false_promises", "consistent_terms"]
    assert preview.affected_calls == 2
    assert preview.affected_pairs == 3
    assert preview.affected_pair_count == 3
    assert preview.estimated_llm_calls == 3
    assert set(preview.pairs) == {
        ("c1", "consistent_terms"),
        ("c2", "no_false_promises"),
        ("c2", "consistent_terms"),
    }
    assert preview.bumped_versions == {"consistent_terms": 2}
    assert "outside" not in preview.call_ids
    # Preview must not create the synthetic dependent version.
    assert con.execute(
        "SELECT MAX(version) FROM policies WHERE policy_id='consistent_terms'"
    ).fetchone()[0] == 1


def test_preview_no_dependents_only_returns_selected_policy():
    con = _con()
    sync_policies(con)
    _add_call(con, "c1")
    preview = preview_reaudit(con, ["no_false_promises"], no_dependents=True)
    assert preview.affected_policies == ["no_false_promises"]
    assert preview.pairs == [("c1", "no_false_promises")]


def test_preview_unknown_policy_raises():
    con = _con()
    sync_policies(con)
    with pytest.raises(UnknownPolicyError):
        preview_reaudit(con, ["not_a_policy"])


def test_run_reaudit_creates_job_updates_progress_and_writes_verdicts():
    con = _con()
    ingest_call(con, _record("c1"))
    result = run_reaudit(
        con,
        ["no_threats"],
        llm_client=HeuristicMockLLMClient(),
        rate_limit=1000,
    )
    assert result.status == "DONE"
    assert result.job_id is not None
    assert result.done == 1
    assert result.total == 1
    row = con.execute(
        "SELECT status, done, total FROM reaudit_jobs WHERE job_id = ?",
        (result.job_id,),
    ).fetchone()
    assert row == ("DONE", 1, 1)
    assert con.execute(
        "SELECT COUNT(*) FROM verdicts WHERE call_id='c1' AND policy_id='no_threats'"
    ).fetchone()[0] == 1


def test_run_reaudit_dry_run_does_not_create_job():
    con = _con()
    ingest_call(con, _record("c1"))
    before = con.execute("SELECT COUNT(*) FROM reaudit_jobs").fetchone()[0]
    result = run_reaudit(con, ["no_threats"], dry_run=True)
    assert result.status == "DRY_RUN"
    assert result.job_id is None
    assert con.execute("SELECT COUNT(*) FROM reaudit_jobs").fetchone()[0] == before
    assert con.execute("SELECT COUNT(*) FROM policies").fetchone()[0] == 0


def test_run_reaudit_async_bumps_dependent_version_and_audits_it():
    con = _con()
    ingest_call(con, _record("c1"))
    sync_policies(con)
    _add_verdict(con, "c1", "no_false_promises")
    _add_verdict(con, "c1", "consistent_terms")

    result = asyncio.run(
        run_reaudit_async(
            con,
            ["no_false_promises"],
            llm_client=HeuristicMockLLMClient(),
            config=AuditConfig(
                max_retries=0,
                clear_pass_sample_rate=0.0,
                enable_reconcile_loop=False,
                enable_dlq_replay_loop=False,
            ),
            rate_limit=1000,
        )
    )
    assert result.status == "DONE"
    assert result.total == 1
    assert con.execute(
        "SELECT MAX(version) FROM policies WHERE policy_id='consistent_terms'"
    ).fetchone()[0] == 2
    assert con.execute(
        "SELECT COUNT(*) FROM verdicts WHERE call_id='c1' AND policy_id='consistent_terms' AND policy_version=2"
    ).fetchone()[0] == 1


def test_preview_models_expose_dict_and_list_aliases():
    con = _con()
    sync_policies(con)
    _add_call(con, "c1")
    plan = preview_reaudit(con, ["no_false_promises"], no_dependents=True)
    assert plan.calls == plan.call_ids == ["c1"]
    assert plan.affected_call_ids == ["c1"]
    assert plan.selected_policies == ["no_false_promises"]
    assert plan.affected_policy_ids == ["no_false_promises"]
    assert plan.estimated_calls == plan.estimated_llm_calls
    assert plan.get("affected_calls") == 1
    assert plan["pairs"] == [["c1", "no_false_promises"]]
