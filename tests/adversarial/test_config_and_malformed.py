"""Bad dependency config and malformed sample records fail safely."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from auditor import db
from auditor.ingest import ingest_call
from auditor.reaudit import PolicyDependencyCycleError, sync_policies

ROOT = Path(__file__).resolve().parents[2]


def con():
    c = db.connect(":memory:")
    db.init_schema(c)
    return c


def test_dependency_cycle_yaml_is_rejected_at_load_time(tmp_path):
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
    deps = tmp_path / "deps.yaml"
    deps.write_text("dependencies:\n  - policy: a\n    depends_on: [b]\n  - policy: b\n    depends_on: [a]\n", encoding="utf-8")
    with pytest.raises(PolicyDependencyCycleError):
        sync_policies(con(), policies, deps)


def test_malformed_edge_inputs_end_in_failed_not_silent_drop():
    c = con()
    records = [
        json.loads(line)
        for line in (ROOT / "data" / "sample" / "edge_inputs.jsonl").read_text().splitlines()
        if line.strip()
    ]
    results = [ingest_call(c, rec) for rec in records]
    assert all(result.status == "failed" for result in results)
    states = c.execute("SELECT call_id, state, reason FROM ledger ORDER BY call_id").fetchall()
    assert len(states) == len(records)
    assert {state for _, state, _ in states} == {"FAILED"}
    assert all(reason.startswith("VALIDATION:") for _, _, reason in states)
    assert c.execute("SELECT COUNT(*) FROM calls").fetchone()[0] == len(records)
