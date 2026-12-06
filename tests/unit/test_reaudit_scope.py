"""Transitive dependency scope, cycle rejection, and dry-run counts."""
from __future__ import annotations

import pytest

from auditor import db
from auditor.reaudit import (
    PolicyDependencyCycleError,
    dependent_closure,
    preview_reaudit,
    sync_policies,
)

POLICIES = """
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
  - id: c
    version: 1
    type: local
    text: c
    active_from: '2026-01-01'
  - id: d
    version: 1
    type: local
    text: d
    active_from: '2026-01-01'
"""

DEPS = """
dependencies:
  - policy: b
    depends_on: [a]
  - policy: c
    depends_on: [b]
  - policy: d
    depends_on: []
"""


def con():
    c = db.connect(":memory:")
    db.init_schema(c)
    return c


def add_call(c, call_id, started_at="2026-11-10T10:00:00"):
    c.execute(
        "INSERT INTO calls (call_id, started_at, language, source) VALUES (?,?,?,?)",
        (call_id, started_at, "en", "synthetic"),
    )
    c.execute(
        "INSERT INTO ledger (call_id, state, reason, updated_at) VALUES (?,?,?,?)",
        (call_id, "AUDITED", None, started_at),
    )
    c.commit()


def add_verdict(c, call_id, policy_id, version=1):
    c.execute(
        "INSERT INTO verdicts (call_id, policy_id, policy_version, model, verdict, evidence, created_at) "
        "VALUES (?,?,?,?,?,?,?)",
        (call_id, policy_id, version, "rule-engine", "PASS", None, "2026-11-10T10:00:00"),
    )
    c.commit()


def test_dependent_closure_is_transitive_and_deterministic():
    graph = {"b": {"a"}, "c": {"b"}, "d": set()}
    assert dependent_closure(["a"], graph) == ["a", "b", "c"]
    assert dependent_closure(["a"], graph, include_dependents=False) == ["a"]
    assert dependent_closure(["b", "a"], graph) == ["b", "a", "c"]


def test_dependency_cycle_is_rejected_at_load_time(tmp_path):
    policies = tmp_path / "policies.yaml"
    policies.write_text(POLICIES, encoding="utf-8")
    deps = tmp_path / "deps.yaml"
    deps.write_text(
        "dependencies:\n  - policy: a\n    depends_on: [b]\n  - policy: b\n    depends_on: [a]\n",
        encoding="utf-8",
    )
    c = con()
    with pytest.raises(PolicyDependencyCycleError):
        sync_policies(c, policies, deps)


def test_preview_selects_only_selected_policy_and_transitive_dependents_in_window(tmp_path):
    policies = tmp_path / "policies.yaml"
    policies.write_text(POLICIES, encoding="utf-8")
    deps = tmp_path / "deps.yaml"
    deps.write_text(DEPS, encoding="utf-8")

    c = con()
    sync_policies(c, policies, deps)
    add_call(c, "inside_a", "2026-11-10T10:00:00")
    add_call(c, "inside_b", "2026-11-20T10:00:00")
    add_call(c, "outside", "2026-12-10T10:00:00")
    for call_id in ("inside_a", "inside_b", "outside"):
        for policy_id in ("a", "b", "c", "d"):
            add_verdict(c, call_id, policy_id)

    preview = preview_reaudit(
        c,
        ["a"],
        since="2026-11-01",
        until="2026-11-30",
        policies_path=policies,
        deps_path=deps,
    )

    assert preview.affected_policies == ["a", "b", "c"]
    assert "d" not in preview.affected_policies
    assert set(preview.call_ids) == {"inside_a", "inside_b"}
    assert "outside" not in preview.call_ids
    # A already has current-version verdicts, so only its dependents are
    # missing/bumped; unrelated policy d and out-of-window calls stay excluded.
    assert set(preview.pairs) == {
        ("inside_a", "b"),
        ("inside_a", "c"),
        ("inside_b", "b"),
        ("inside_b", "c"),
    }
    assert preview.bumped_versions == {"b": 2, "c": 2}


def test_dry_run_counts_without_creating_jobs_or_verdicts(tmp_path):
    policies = tmp_path / "policies.yaml"
    policies.write_text(POLICIES, encoding="utf-8")
    deps = tmp_path / "deps.yaml"
    deps.write_text(DEPS, encoding="utf-8")

    c = con()
    sync_policies(c, policies, deps)
    add_call(c, "c1")
    before = (
        c.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0],
        c.execute("SELECT COUNT(*) FROM reaudit_jobs").fetchone()[0],
        c.execute("SELECT COUNT(*) FROM policies").fetchone()[0],
    )
    preview = preview_reaudit(c, ["a"], policies_path=policies, deps_path=deps)
    assert preview.affected_calls == 1
    assert preview.affected_pairs == 3
    assert preview.estimated_llm_calls == 3
    after = (
        c.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0],
        c.execute("SELECT COUNT(*) FROM reaudit_jobs").fetchone()[0],
        c.execute("SELECT COUNT(*) FROM policies").fetchone()[0],
    )
    assert before == after
