"""Policy-version re-audit planning and execution.

The re-audit path answers one question: which ``(call_id, policy_id)`` pairs
lack a verdict for the current policy version in the requested date window?
Selected policies pull in their transitive dependents, because a dependency
change can invalidate a dependent policy even when the dependent's own text
did not change.
"""
from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import yaml
from pydantic import Field

from .audit import AuditConfig, AuditOutcome, audit_call
from .ledger import now_iso
from .llm_client import HeuristicMockLLMClient, LLMClient
from .models import Policy, PolicyType, ReauditPlan

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICIES_PATH = _ROOT / "config" / "policies.yaml"
DEFAULT_DEPS_PATH = _ROOT / "config" / "policy_deps.yaml"


class PolicyConfigError(ValueError):
    """Base error for invalid policy configuration."""


class PolicyDependencyCycleError(PolicyConfigError):
    """Raised when config/policy_deps.yaml contains a dependency cycle."""


class UnknownPolicyError(PolicyConfigError):
    """Raised when a requested or referenced policy is not defined."""


DependencyCycleError = PolicyDependencyCycleError
PolicyDependencyError = PolicyConfigError


# ------------------------------------------------------------------ config sync
@dataclass
class PolicySyncResult:
    """Outcome of mirroring policy YAML files into SQLite."""

    policies: dict[str, Policy] = field(default_factory=dict)
    dependencies: dict[str, set[str]] = field(default_factory=dict)
    current_versions: dict[str, int] = field(default_factory=dict)
    policy_count: int = 0
    dependency_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "policies": self.policy_count,
            "policy_count": self.policy_count,
            "dependencies": self.dependency_count,
            "dependency_count": self.dependency_count,
            "current_versions": dict(self.current_versions),
            "policy_versions": dict(self.current_versions),
            "dependency_graph": {k: sorted(v) for k, v in self.dependencies.items()},
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    @property
    def versions(self) -> dict[str, int]:
        return self.current_versions

    @property
    def policy_versions(self) -> dict[str, int]:
        return self.current_versions


def load_policy_config(
    policies_path: str | Path = DEFAULT_POLICIES_PATH,
    deps_path: str | Path = DEFAULT_DEPS_PATH,
) -> tuple[dict[str, Policy], dict[str, set[str]]]:
    """Load and validate policy definitions and dependency edges from YAML."""
    raw = yaml.safe_load(Path(policies_path).read_text(encoding="utf-8")) or {}
    raw_policies = raw.get("policies") or []
    policies: dict[str, Policy] = {}
    for item in raw_policies:
        policy = item if isinstance(item, Policy) else Policy.model_validate(item)
        if policy.policy_id in policies:
            raise PolicyConfigError(f"duplicate policy id: {policy.policy_id}")
        policies[policy.policy_id] = policy

    deps_raw = yaml.safe_load(Path(deps_path).read_text(encoding="utf-8")) if Path(deps_path).exists() else {}
    deps_raw = deps_raw or {}
    dependencies: dict[str, set[str]] = defaultdict(set)
    for edge in deps_raw.get("dependencies") or []:
        policy_id = str(edge.get("policy") or "").strip()
        depends_on = edge.get("depends_on") or []
        if isinstance(depends_on, str):
            depends_on = [depends_on]
        if not policy_id:
            raise PolicyConfigError("dependency edge is missing policy")
        dependencies[policy_id].update(str(item).strip() for item in depends_on if str(item).strip())

    _validate_graph(policies, dependencies)
    return policies, {key: set(value) for key, value in dependencies.items()}


def _validate_graph(policies: dict[str, Policy], dependencies: dict[str, set[str]]) -> None:
    for policy_id, deps in dependencies.items():
        if policy_id not in policies:
            raise UnknownPolicyError(f"unknown policy in dependency graph: {policy_id}")
        for dep in deps:
            if dep not in policies:
                raise UnknownPolicyError(
                    f"policy {policy_id!r} depends on unknown policy {dep!r}"
                )
            if dep == policy_id:
                raise PolicyDependencyCycleError(
                    f"policy {policy_id!r} depends on itself"
                )

    visiting: set[str] = set()
    visited: set[str] = set()
    stack: list[str] = []

    def visit(node: str) -> None:
        if node in visited:
            return
        if node in visiting:
            cycle = " -> ".join(stack + [node])
            raise PolicyDependencyCycleError(f"dependency cycle: {cycle}")
        visiting.add(node)
        stack.append(node)
        for child in sorted(dependencies.get(node, ())):
            visit(child)
        stack.pop()
        visiting.remove(node)
        visited.add(node)

    for policy_id in policies:
        visit(policy_id)


def sync_policies(
    con: sqlite3.Connection,
    policies_path: str | Path = DEFAULT_POLICIES_PATH,
    deps_path: str | Path = DEFAULT_DEPS_PATH,
    **kwargs: Any,
) -> PolicySyncResult:
    """Mirror YAML policy definitions and dependency edges into SQLite.

    Existing historical policy versions are retained for verdict foreign keys.
    The current dependency graph is replaced with the YAML graph.
    """
    policies_path = kwargs.pop("policies", kwargs.pop("policy_path", policies_path))
    deps_path = kwargs.pop(
        "deps", kwargs.pop("dependencies_path", kwargs.pop("deps_file", deps_path))
    )
    policies, dependencies = load_policy_config(policies_path, deps_path)
    with con:
        for policy in policies.values():
            con.execute(
                "INSERT INTO policies "
                "(policy_id, version, type, text, active_from, params_json) "
                "VALUES (?,?,?,?,?,?) "
                "ON CONFLICT(policy_id, version) DO UPDATE SET "
                "  type = excluded.type, text = excluded.text, "
                "  active_from = excluded.active_from, params_json = excluded.params_json",
                (
                    policy.policy_id,
                    int(policy.version),
                    policy.type.value if isinstance(policy.type, PolicyType) else str(policy.type),
                    policy.text,
                    str(policy.active_from),
                    json.dumps(policy.params, sort_keys=True) if policy.params else None,
                ),
            )
        con.execute("DELETE FROM policy_deps")
        for policy_id, deps in dependencies.items():
            for dep in sorted(deps):
                con.execute(
                    "INSERT INTO policy_deps (policy_id, depends_on_policy_id) VALUES (?,?)",
                    (policy_id, dep),
                )
    current = load_current_policy_versions(con)
    return PolicySyncResult(
        policies=policies,
        dependencies=dependencies,
        current_versions=current,
        policy_count=len(policies),
        dependency_count=sum(len(v) for v in dependencies.values()),
    )


sync_policy_config = sync_policies
load_policy_definitions = load_policy_config


# ------------------------------------------------------------------ graph helpers
def load_current_policy_versions(con: sqlite3.Connection) -> dict[str, int]:
    rows = con.execute(
        "SELECT policy_id, MAX(version) FROM policies GROUP BY policy_id"
    ).fetchall()
    return {str(policy_id): int(version) for policy_id, version in rows}


def load_dependency_graph(con: sqlite3.Connection) -> dict[str, set[str]]:
    rows = con.execute(
        "SELECT policy_id, depends_on_policy_id FROM policy_deps"
    ).fetchall()
    graph: dict[str, set[str]] = defaultdict(set)
    for policy_id, dep in rows:
        graph[str(policy_id)].add(str(dep))
    return {key: set(value) for key, value in graph.items()}


def dependent_closure(
    selected: Iterable[str],
    dependencies: dict[str, set[str]],
    include_dependents: bool = True,
) -> list[str]:
    """Return selected policies plus transitive policies that depend on them."""
    ordered: list[str] = []
    seen: set[str] = set()
    for policy_id in selected:
        policy_id = str(policy_id)
        if policy_id not in seen:
            seen.add(policy_id)
            ordered.append(policy_id)
    if not include_dependents:
        return ordered

    reverse: dict[str, set[str]] = defaultdict(set)
    for policy_id, deps in dependencies.items():
        for dep in deps:
            reverse[str(dep)].add(str(policy_id))

    queue = deque(ordered)
    while queue:
        current = queue.popleft()
        for dependent in sorted(reverse.get(current, ())):
            if dependent not in seen:
                seen.add(dependent)
                ordered.append(dependent)
                queue.append(dependent)
    return ordered


def transitive_dependents(
    selected: Iterable[str],
    dependencies: dict[str, set[str]],
) -> set[str]:
    selected_set = {str(item) for item in selected}
    return set(dependent_closure(selected_set, dependencies, True)) - selected_set


dependency_closure = dependent_closure
transitive_closure = dependent_closure


# ------------------------------------------------------------------ date / query helpers
def _normalize_date_arg(value: Any) -> tuple[Optional[str], bool]:
    if value is None or value == "":
        return None, False
    if isinstance(value, datetime):
        return value.replace(microsecond=0).isoformat(), False
    if isinstance(value, date):
        return value.isoformat(), True
    text = str(value).strip()
    if not text:
        return None, False
    return text, len(text) == 10 and text[4] == "-" and text[7] == "-"


def _call_filter(
    since: Any = None,
    until: Any = None,
) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    since_value, since_is_date = _normalize_date_arg(since)
    until_value, until_is_date = _normalize_date_arg(until)
    if since_value:
        clauses.append(
            "substr(c.started_at,1,10) >= ?" if since_is_date else "c.started_at >= ?"
        )
        params.append(since_value)
    if until_value:
        clauses.append(
            "substr(c.started_at,1,10) <= ?" if until_is_date else "c.started_at <= ?"
        )
        params.append(until_value)
    if clauses:
        clauses.append("c.started_at IS NOT NULL")
    return (" AND " + " AND ".join(clauses)) if clauses else "", params


def _candidate_call_ids(
    con: sqlite3.Connection,
    since: Any = None,
    until: Any = None,
) -> list[str]:
    where, params = _call_filter(since, until)
    rows = con.execute(
        f"SELECT c.call_id FROM calls c WHERE 1=1{where} ORDER BY c.call_id",
        params,
    ).fetchall()
    return [str(row[0]) for row in rows]


def _missing_verdict_call_ids(
    con: sqlite3.Connection,
    policy_id: str,
    version: int,
    since: Any = None,
    until: Any = None,
) -> list[str]:
    where, params = _call_filter(since, until)
    rows = con.execute(
        "SELECT c.call_id FROM calls c "
        "WHERE NOT EXISTS ("
        "  SELECT 1 FROM verdicts v WHERE v.call_id = c.call_id "
        "  AND v.policy_id = ? AND v.policy_version = ?"
        f"){where} ORDER BY c.call_id",
        [policy_id, int(version), *params],
    ).fetchall()
    return [str(row[0]) for row in rows]


def _has_current_verdicts(con: sqlite3.Connection, policy_id: str, version: int) -> bool:
    return (
        con.execute(
            "SELECT 1 FROM verdicts WHERE policy_id = ? AND policy_version = ? LIMIT 1",
            (policy_id, int(version)),
        ).fetchone()
        is not None
    )


def _policy_from_db(
    con: sqlite3.Connection,
    policy_id: str,
    version: Optional[int] = None,
) -> Optional[Policy]:
    sql = "SELECT policy_id, version, type, text, active_from, params_json FROM policies WHERE policy_id = ?"
    params: list[Any] = [policy_id]
    if version is not None:
        sql += " AND version = ?"
        params.append(int(version))
    sql += " ORDER BY version DESC LIMIT 1"
    row = con.execute(sql, params).fetchone()
    if row is None:
        return None
    params_dict = json.loads(row[5]) if row[5] else {}
    return Policy(
        policy_id=row[0],
        version=int(row[1]),
        type=PolicyType(row[2]),
        text=row[3],
        active_from=row[4],
        params=params_dict,
    )


# ------------------------------------------------------------------ preview
class ReauditPreview(ReauditPlan):
    """Dry-run plan with the concrete affected pairs."""

    pairs: list[tuple[str, str]] = Field(default_factory=list)
    pairs_by_call: dict[str, list[str]] = Field(default_factory=dict)
    affected_pair_count: int = 0
    bumped_versions: dict[str, int] = Field(default_factory=dict)
    dry_run: bool = True

    def to_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["pairs"] = [list(pair) for pair in self.pairs]
        payload["affected_pair_count"] = self.affected_pair_count or len(self.pairs)
        return payload

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    @property
    def calls(self) -> list[str]:
        return self.call_ids

    @property
    def affected_call_ids(self) -> list[str]:
        return self.call_ids

    @property
    def affected_policy_ids(self) -> list[str]:
        return self.affected_policies

    @property
    def selected_policies(self) -> list[str]:
        return self.requested_policies

    @property
    def pair_count(self) -> int:
        return self.affected_pairs

    @property
    def estimated_calls(self) -> int:
        return self.estimated_llm_calls


def preview_reaudit(
    con: sqlite3.Connection,
    policies: Sequence[str] | str | None = None,
    *,
    policy_ids: Sequence[str] | str | None = None,
    selected_policies: Sequence[str] | str | None = None,
    since: Any = None,
    until: Any = None,
    include_dependents: bool = True,
    no_dependents: bool = False,
    policies_path: str | Path = DEFAULT_POLICIES_PATH,
    deps_path: str | Path = DEFAULT_DEPS_PATH,
    sync: bool = False,
    prompt_style: str = "grouped",
    **kwargs: Any,
) -> ReauditPreview:
    """Return affected calls/pairs and an LLM-call estimate without DB writes."""
    if kwargs.get("dependencies_path"):
        deps_path = kwargs["dependencies_path"]
    if kwargs.get("policy_path"):
        policies_path = kwargs["policy_path"]
    if kwargs.get("deps_file"):
        deps_path = kwargs["deps_file"]
    if sync:
        sync_policies(con, policies_path, deps_path)
    if selected_policies is not None:
        policies = selected_policies
    if policy_ids is not None:
        policies = policy_ids
    if no_dependents:
        include_dependents = False
    if isinstance(policies, str):
        selected = [policies]
    elif policies is None:
        selected = []
    else:
        selected = [str(item) for item in policies]

    try:
        config_defs, config_deps = load_policy_config(policies_path, deps_path)
    except FileNotFoundError:
        config_defs, config_deps = {}, {}
    db_versions = load_current_policy_versions(con)
    # Use the newer of DB and config so an unsynced config bump is visible.
    versions: dict[str, int] = dict(db_versions)
    for policy_id, policy in config_defs.items():
        versions[policy_id] = max(versions.get(policy_id, 0), int(policy.version))
    if not versions:
        raise UnknownPolicyError("no policies are defined in the database or config")

    if not selected:
        selected = sorted(versions)
    unknown = [policy_id for policy_id in selected if policy_id not in versions]
    if unknown:
        raise UnknownPolicyError(f"unknown policy id(s): {', '.join(unknown)}")

    graph = load_dependency_graph(con)
    if not graph:
        graph = config_deps
    affected = dependent_closure(selected, graph, include_dependents)
    unknown_affected = [policy_id for policy_id in affected if policy_id not in versions]
    if unknown_affected:
        raise UnknownPolicyError(
            f"unknown dependent policy id(s): {', '.join(unknown_affected)}"
        )
    selected_set = set(selected)

    candidate_calls = _candidate_call_ids(con, since, until)
    effective_versions: dict[str, int] = {}
    bumped_versions: dict[str, int] = {}
    for policy_id in affected:
        current = int(versions[policy_id])
        effective = current
        # A dependent must be re-evaluated even when its own version is unchanged.
        if include_dependents and policy_id not in selected_set and _has_current_verdicts(
            con, policy_id, current
        ):
            effective = current + 1
            bumped_versions[policy_id] = effective
        effective_versions[policy_id] = effective

    pairs: list[tuple[str, str]] = []
    for policy_id in affected:
        version = effective_versions[policy_id]
        if version != int(versions[policy_id]) and candidate_calls:
            # Synthetic bump: no verdicts can exist yet, so every candidate call is affected.
            call_ids = candidate_calls
        else:
            call_ids = _missing_verdict_call_ids(con, policy_id, version, since, until)
        pairs.extend((call_id, policy_id) for call_id in call_ids)

    pairs = sorted(set(pairs), key=lambda item: (item[0], item[1]))
    call_ids = sorted({call_id for call_id, _ in pairs})
    pairs_by_call: dict[str, list[str]] = defaultdict(list)
    for call_id, policy_id in pairs:
        pairs_by_call[call_id].append(policy_id)

    return ReauditPreview(
        requested_policies=list(selected),
        affected_policies=list(affected),
        policy_versions={pid: int(effective_versions[pid]) for pid in affected},
        include_dependents=include_dependents,
        since=_normalize_date_arg(since)[0],
        until=_normalize_date_arg(until)[0],
        affected_calls=len(call_ids),
        affected_pairs=len(pairs),
        estimated_llm_calls=len(pairs),
        call_ids=call_ids,
        pairs=pairs,
        pairs_by_call={key: sorted(value) for key, value in pairs_by_call.items()},
        affected_pair_count=len(pairs),
        bumped_versions=bumped_versions,
        dry_run=True,
    )


# ------------------------------------------------------------------ execution
@dataclass
class ReauditResult:
    """Result of a re-audit job or dry-run preview."""

    job_id: Optional[int]
    status: str
    preview: ReauditPreview
    done: int = 0
    total: int = 0
    failed: int = 0
    errors: list[str] = field(default_factory=list)
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    outcomes: list[AuditOutcome] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status in {"DONE", "DRY_RUN", "QUEUED"}

    @property
    def id(self) -> Optional[int]:
        return self.job_id

    @property
    def affected_calls(self) -> int:
        return self.preview.affected_calls

    @property
    def affected_pairs(self) -> int:
        return self.preview.affected_pairs

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "done": self.done,
            "total": self.total,
            "failed": self.failed,
            "errors": list(self.errors),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "ok": self.ok,
            "preview": self.preview.to_dict(),
            "outcomes": [outcome.to_dict() for outcome in self.outcomes],
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)


def _update_job(
    con: sqlite3.Connection,
    job_id: int,
    *,
    status: Optional[str] = None,
    done: Optional[int] = None,
    total: Optional[int] = None,
) -> None:
    fields: list[str] = []
    params: list[Any] = []
    if status is not None:
        fields.append("status = ?")
        params.append(status)
    if done is not None:
        fields.append("done = ?")
        params.append(int(done))
    if total is not None:
        fields.append("total = ?")
        params.append(int(total))
    if not fields:
        return
    params.append(job_id)
    with con:
        con.execute(f"UPDATE reaudit_jobs SET {', '.join(fields)} WHERE job_id = ?", params)


def _policy_map_for_plan(
    con: sqlite3.Connection,
    preview: ReauditPreview,
    policies_path: str | Path,
    deps_path: str | Path = DEFAULT_DEPS_PATH,
) -> dict[str, Policy]:
    try:
        config_defs, _ = load_policy_config(policies_path, deps_path)
    except FileNotFoundError:
        config_defs = {}
    result: dict[str, Policy] = {}
    for policy_id in preview.affected_policies:
        version = int(preview.policy_versions[policy_id])
        base = config_defs.get(policy_id) or _policy_from_db(con, policy_id, version)
        if base is None:
            raise UnknownPolicyError(f"policy {policy_id!r} has no definition")
        result[policy_id] = base.model_copy(update={"version": version})
    return result


async def run_reaudit_async(
    con: sqlite3.Connection,
    policies: Sequence[str] | str | None = None,
    *,
    policy_ids: Sequence[str] | str | None = None,
    since: Any = None,
    until: Any = None,
    include_dependents: bool = True,
    no_dependents: bool = False,
    dry_run: bool = False,
    rate_limit: Optional[float] = None,
    llm_client: Optional[LLMClient] = None,
    config: Optional[AuditConfig] = None,
    policies_path: str | Path = DEFAULT_POLICIES_PATH,
    deps_path: str | Path = DEFAULT_DEPS_PATH,
    prompt_style: str = "grouped",
    sync: bool = True,
    job_id: Optional[int] = None,
    **kwargs: Any,
) -> ReauditResult:
    """Execute a re-audit job, or return a preview when ``dry_run`` is true.

    ``job_id`` lets a caller (for example the web UI) create the job row first
    and then hand it to the background runner without creating a duplicate.
    """
    if kwargs.get("selected_policies") is not None:
        policies = kwargs["selected_policies"]
    if policy_ids is not None:
        policies = policy_ids
    if kwargs.get("rate_limit_n") is not None:
        rate_limit = kwargs["rate_limit_n"]
    if kwargs.get("dependencies_path"):
        deps_path = kwargs["dependencies_path"]
    if kwargs.get("deps_file"):
        deps_path = kwargs["deps_file"]
    if kwargs.get("policy_path"):
        policies_path = kwargs["policy_path"]
    if sync and not dry_run:
        sync_policies(con, policies_path, deps_path)
    preview = preview_reaudit(
        con,
        policies,
        since=since,
        until=until,
        include_dependents=include_dependents,
        no_dependents=no_dependents,
        policies_path=policies_path,
        deps_path=deps_path,
        sync=False,
        prompt_style=prompt_style,
    )
    if dry_run:
        return ReauditResult(
            job_id=None,
            status="DRY_RUN",
            preview=preview,
            done=0,
            total=preview.affected_calls,
        )

    params = {
        "requested_policies": preview.requested_policies,
        "affected_policies": preview.affected_policies,
        "policy_versions": preview.policy_versions,
        "include_dependents": preview.include_dependents,
        "since": preview.since,
        "until": preview.until,
        "rate_limit": rate_limit,
        "dry_run": False,
    }
    params_json = json.dumps(params, sort_keys=True)
    with con:
        if job_id is None:
            cursor = con.execute(
                "INSERT INTO reaudit_jobs (params_json, status, done, total) VALUES (?,?,?,?)",
                (params_json, "QUEUED", 0, preview.affected_calls),
            )
            job_id = int(cursor.lastrowid)
        else:
            existing = con.execute(
                "SELECT job_id FROM reaudit_jobs WHERE job_id = ?", (int(job_id),)
            ).fetchone()
            if existing is None:
                raise KeyError(f"re-audit job not found: {job_id}")
            con.execute(
                "UPDATE reaudit_jobs SET params_json = ?, status = 'QUEUED', done = 0, total = ? "
                "WHERE job_id = ?",
                (params_json, preview.affected_calls, int(job_id)),
            )
    started_at = now_iso()
    _update_job(con, job_id, status="RUNNING")
    if preview.affected_calls == 0:
        _update_job(con, job_id, status="DONE", done=0, total=0)
        return ReauditResult(
            job_id=job_id,
            status="DONE",
            preview=preview,
            done=0,
            total=0,
            started_at=started_at,
            finished_at=now_iso(),
        )

    client = llm_client or HeuristicMockLLMClient()
    audit_config = config or AuditConfig(
        prompt_style=prompt_style,
        clear_pass_sample_rate=0.0,
        max_retries=0,
        enable_reconcile_loop=False,
        enable_dlq_replay_loop=False,
    )
    policy_map = _policy_map_for_plan(con, preview, policies_path, deps_path)
    outcomes: list[AuditOutcome] = []
    errors: list[str] = []
    done = 0
    failed = 0
    last_started: Optional[float] = None
    try:
        for call_id in preview.call_ids:
            policy_subset = [
                policy_map[policy_id]
                for policy_id in preview.pairs_by_call.get(call_id, [])
                if policy_id in policy_map
            ]
            if not policy_subset:
                continue
            if rate_limit is not None and float(rate_limit) > 0 and last_started is not None:
                interval = 1.0 / float(rate_limit)
                elapsed = time.monotonic() - last_started
                if elapsed < interval:
                    await asyncio.sleep(interval - elapsed)
            last_started = time.monotonic()
            outcome = await audit_call(
                con,
                call_id,
                policy_subset,
                client,
                audit_config,
            )
            outcomes.append(outcome)
            done += 1
            if outcome.state.value == "FAILED":
                failed += 1
                if outcome.error:
                    errors.append(f"{call_id}: {outcome.error}")
            _update_job(con, job_id, done=done)
        _update_job(con, job_id, status="DONE", done=done, total=preview.affected_calls)
        return ReauditResult(
            job_id=job_id,
            status="DONE",
            preview=preview,
            done=done,
            total=preview.affected_calls,
            failed=failed,
            errors=errors,
            started_at=started_at,
            finished_at=now_iso(),
            outcomes=outcomes,
        )
    except Exception as exc:
        logger.exception("Re-audit job %s failed", job_id)
        _update_job(con, job_id, status="FAILED", done=done, total=preview.affected_calls)
        return ReauditResult(
            job_id=job_id,
            status="FAILED",
            preview=preview,
            done=done,
            total=preview.affected_calls,
            failed=failed,
            errors=[*errors, f"{type(exc).__name__}: {exc}"],
            started_at=started_at,
            finished_at=now_iso(),
            outcomes=outcomes,
        )


def run_reaudit(
    con: sqlite3.Connection,
    policies: Sequence[str] | str | None = None,
    **kwargs: Any,
) -> ReauditResult:
    """Synchronous re-audit entry point used by the CLI."""
    return asyncio.run(run_reaudit_async(con, policies, **kwargs))


run_reaudit_sync = run_reaudit


# Compatibility aliases used by UI/service code.
plan_reaudit = preview_reaudit
execute_reaudit = run_reaudit
closure_of_dependents = dependent_closure
find_dependent_policies = transitive_dependents
