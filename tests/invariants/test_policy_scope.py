"""A policy change re-audits only that policy and its transitive dependents."""
from __future__ import annotations

from auditor import db
from auditor.reaudit import preview_reaudit, sync_policies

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
  - id: unrelated
    version: 1
    type: local
    text: unrelated
    active_from: '2026-01-01'
"""

DEPS = """
dependencies:
  - policy: b
    depends_on: [a]
  - policy: c
    depends_on: [b]
"""


def test_policy_change_scope_is_transitive_and_date_bounded(tmp_path):
    policies = tmp_path / "policies.yaml"
    policies.write_text(POLICIES, encoding="utf-8")
    deps = tmp_path / "deps.yaml"
    deps.write_text(DEPS, encoding="utf-8")

    c = db.connect(":memory:")
    db.init_schema(c)
    sync_policies(c, policies, deps)
    for call_id, started in (
        ("in_a", "2026-11-05T10:00:00"),
        ("in_b", "2026-11-25T10:00:00"),
        ("out", "2026-12-05T10:00:00"),
    ):
        c.execute(
            "INSERT INTO calls (call_id, started_at, language, source) VALUES (?,?,?,?)",
            (call_id, started, "en", "synthetic"),
        )
        c.execute(
            "INSERT INTO ledger (call_id, state, reason, updated_at) VALUES (?,?,?,?)",
            (call_id, "AUDITED", None, started),
        )
        for policy_id in ("a", "b", "c", "unrelated"):
            c.execute(
                "INSERT INTO verdicts (call_id, policy_id, policy_version, model, verdict, evidence, created_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (call_id, policy_id, 1, "rule-engine", "PASS", None, started),
            )
    c.commit()

    preview = preview_reaudit(
        c,
        ["a"],
        since="2026-11-01",
        until="2026-11-30",
        policies_path=policies,
        deps_path=deps,
    )
    assert preview.affected_policies == ["a", "b", "c"]
    assert "unrelated" not in preview.affected_policies
    assert set(preview.call_ids) == {"in_a", "in_b"}
    assert all(call_id in {"in_a", "in_b"} for call_id, _ in preview.pairs)
    assert all(policy_id in {"a", "b", "c"} for _, policy_id in preview.pairs)
