"""Command-line interface for the post-call compliance auditor."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from . import db, ledger, resilience
from .audit import AuditConfig, AuditWorkerPool, run_audit_batch
from .env import load_env
from .llm_client import HeuristicMockLLMClient, LLMClient, make_client
from .models import LedgerState
from .reaudit import (
    DEFAULT_DEPS_PATH,
    DEFAULT_POLICIES_PATH,
    preview_reaudit,
    run_reaudit,
    sync_policies,
)
from .purge import DEFAULT_RETENTION_PATH, purge_expired
from .review_queue import review_queue_summary
from .rules import load_policies

_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = "auditor.db"
DEFAULT_SAMPLE_DIR = _ROOT / "data" / "sample"
DEFAULT_BENCHMARK_RESULTS = _ROOT / "data" / "results" / "benchmark.json"


def _open_db(path: str | Path = DEFAULT_DB, *, init: bool = True) -> sqlite3.Connection:
    con = db.connect(str(path))
    if init:
        db.init_schema(con)
    return con


def _build_client(kind: str = "auto", model: Optional[str] = None) -> LLMClient:
    normalized = (kind or "auto").strip().lower()
    if normalized in {"none", "rules", "rule-engine"}:
        return HeuristicMockLLMClient()
    if normalized == "auto":
        if os.environ.get("AICREDITS_API_KEY"):
            normalized = "aicredits"
        elif os.environ.get("OPENAI_API_KEY"):
            normalized = "openai"
        else:
            print("No provider API key found; using the deterministic heuristic client.", file=sys.stderr)
            normalized = "heuristic"
    kwargs: dict[str, Any] = {}
    if model:
        kwargs["model"] = model
    return make_client(normalized, **kwargs)


def _date_filter(since: Any = None, until: Any = None) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if since:
        text = str(since)
        if len(text) == 10:
            clauses.append("substr(c.started_at,1,10) >= ?")
        else:
            clauses.append("c.started_at >= ?")
        params.append(text)
    if until:
        text = str(until)
        if len(text) == 10:
            clauses.append("substr(c.started_at,1,10) <= ?")
        else:
            clauses.append("c.started_at <= ?")
        params.append(text)
    return ((" AND " + " AND ".join(clauses)) if clauses else ""), params


def _select_call_ids(
    con: sqlite3.Connection,
    call_ids: Optional[Sequence[str]] = None,
    since: Any = None,
    until: Any = None,
    limit: Optional[int] = None,
) -> list[str]:
    if call_ids:
        selected = [str(call_id) for call_id in call_ids]
    else:
        where, params = _date_filter(since, until)
        selected = [
            str(row[0])
            for row in con.execute(
                f"SELECT c.call_id FROM calls c JOIN ledger l USING(call_id) "
                f"WHERE l.state IN ('RECEIVED','TRANSCRIBED'){where} "
                "ORDER BY c.started_at, c.call_id",
                params,
            ).fetchall()
        ]
    if limit is not None and int(limit) > 0:
        selected = selected[: int(limit)]
    return selected


# ------------------------------------------------------------------ summary
def _load_sample_stats(path: str | Path = DEFAULT_BENCHMARK_RESULTS) -> Optional[dict[str, Any]]:
    result_path = Path(path)
    if not result_path.is_file():
        return None
    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    styles = payload.get("styles") or {}
    samples: dict[str, Any] = {}
    for style, metrics in styles.items():
        if not isinstance(metrics, dict):
            continue
        sampled = metrics.get("sampled_clear_passes")
        if sampled:
            sampled_count = int(sampled)
            miss_rate = float(metrics.get("sample_miss_rate") or 0.0)
            misses_raw = metrics.get("sample_misses")
            misses = (
                int(misses_raw)
                if misses_raw is not None
                else round(miss_rate * sampled_count)
            )
            samples[str(style)] = {
                "sampled_clear_passes": sampled_count,
                "sample_misses": misses,
                "sample_miss_rate": miss_rate,
                "llm_calls": int(metrics.get("llm_calls") or 0),
            }
    return samples or None


def summary_report(
    con: sqlite3.Connection,
    *,
    sample_stats_path: str | Path = DEFAULT_BENCHMARK_RESULTS,
) -> dict[str, Any]:
    """Build the terminal-state, violation, review, reconciliation, and sample report."""
    by_state = {state.value: 0 for state in LedgerState}
    for state, count in con.execute("SELECT state, COUNT(*) FROM ledger GROUP BY state"):
        by_state[str(state)] = int(count)
    terminal = sum(count for state, count in by_state.items() if LedgerState(state).is_terminal)
    total_calls = con.execute("SELECT COUNT(*) FROM calls").fetchone()[0]
    non_terminal = sum(by_state.values()) - terminal

    violations_by_policy = {
        str(policy_id): int(count)
        for policy_id, count in con.execute(
            "SELECT policy_id, COUNT(*) FROM verdicts WHERE verdict = 'VIOLATION' "
            "GROUP BY policy_id ORDER BY policy_id"
        ).fetchall()
    }
    review = review_queue_summary(con)
    try:
        reconciliation = ledger.reconcile(con, require_all_terminal=False)
    except ledger.ReconciliationError as exc:
        reconciliation = exc.report
    sample_stats = _load_sample_stats(sample_stats_path)
    sampled = sum(item["sampled_clear_passes"] for item in (sample_stats or {}).values())
    misses = sum(item["sample_misses"] for item in (sample_stats or {}).values())
    return {
        "calls": int(total_calls),
        "terminal_calls": int(terminal),
        "non_terminal_calls": int(non_terminal),
        "ledger_by_state": by_state,
        "violations_by_policy": violations_by_policy,
        "review_queue": review,
        "reconciliation": reconciliation,
        "clear_pass_samples": sample_stats,
        "clear_pass_sampled": sampled,
        "clear_pass_misses": misses,
        "clear_pass_miss_rate": round(misses / sampled, 6) if sampled else 0.0,
    }


def print_summary(report: dict[str, Any]) -> None:
    print("\n=== Audit summary ===")
    print(f"calls: {report['calls']}  terminal: {report['terminal_calls']}  non-terminal: {report['non_terminal_calls']}")
    print("ledger:", ", ".join(f"{state}={count}" for state, count in report["ledger_by_state"].items()))
    if report["violations_by_policy"]:
        print("violations by policy:", ", ".join(f"{policy}={count}" for policy, count in report["violations_by_policy"].items()))
    else:
        print("violations by policy: none")
    review = report["review_queue"]
    print(f"review queue: open={review.get('open', 0)} total={review.get('total', 0)}")
    reconciliation = report["reconciliation"] or {}
    print(
        "reconciliation: "
        f"reconciled={reconciliation.get('reconciled')} "
        f"unaccounted={reconciliation.get('unaccounted_count', 0)} "
        f"stuck={len(reconciliation.get('stuck_call_ids', []))} "
        f"dlq_unresolved={reconciliation.get('dlq_unresolved_count', 0)}"
    )
    samples = report.get("clear_pass_samples")
    if samples:
        print(
            f"clear-pass sample aggregate: {report['clear_pass_sampled']} sampled, "
            f"{report['clear_pass_misses']} misses, "
            f"miss_rate={report['clear_pass_miss_rate']:.3%}"
        )
        for style, stats in samples.items():
            print(
                f"clear-pass sample [{style}]: {stats['sampled_clear_passes']} sampled, "
                f"{stats['sample_misses']} misses, miss_rate={stats['sample_miss_rate']:.3%}"
            )
    else:
        print("clear-pass sample: no benchmark sample stats available")


# ------------------------------------------------------------------ commands
def cmd_seed(args: argparse.Namespace) -> int:
    from . import seed

    forwarded = list(getattr(args, "seed_args", []) or [])
    old_argv = sys.argv
    sys.argv = ["auditor-seed", *forwarded]
    try:
        seed.main()
    finally:
        sys.argv = old_argv
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    con = _open_db(args.db)
    quiet = bool(getattr(args, "_quiet", False))
    call_ids = _select_call_ids(
        con,
        getattr(args, "call_id", None),
        getattr(args, "since", None),
        getattr(args, "until", None),
        getattr(args, "limit", None),
    )
    if not call_ids:
        if getattr(args, "json", False):
            print(json.dumps({"audited": 0, "failed": 0, "outcomes": []}, indent=2))
        elif not quiet:
            print("No calls selected for audit.")
        return 0
    client = _build_client(getattr(args, "client", "auto"), getattr(args, "model", None))
    config = AuditConfig(
        worker_count=getattr(args, "workers", 10),
        clear_pass_sample_rate=getattr(args, "sample_rate", 0.0),
        max_retries=getattr(args, "max_retries", 0),
        enable_reconcile_loop=False,
        enable_dlq_replay_loop=False,
    )
    outcomes = asyncio.run(
        run_audit_batch(
            con,
            call_ids,
            policies=load_policies(),
            llm_client=client,
            config=config,
        )
    )
    failed = sum(1 for outcome in outcomes if outcome.state == LedgerState.FAILED)
    if not quiet:
        if getattr(args, "json", False):
            print(
                json.dumps(
                    {
                        "audited": len(outcomes),
                        "failed": failed,
                        "outcomes": [outcome.to_dict() for outcome in outcomes],
                    },
                    indent=2,
                    default=str,
                )
            )
        else:
            print(f"audited {len(outcomes)} call(s); failed={failed}")
    return 0 if failed == 0 else 1


def cmd_run(args: argparse.Namespace) -> int:
    audit_args = argparse.Namespace(**vars(args))
    audit_args.json = False
    audit_args._quiet = bool(getattr(args, "json", False))
    status = cmd_audit(audit_args)
    con = _open_db(args.db)
    report = summary_report(con, sample_stats_path=getattr(args, "sample_stats", DEFAULT_BENCHMARK_RESULTS))
    if getattr(args, "json", False):
        print(json.dumps(report, indent=2, default=str))
    else:
        print_summary(report)
    return status


def cmd_reaudit(args: argparse.Namespace) -> int:
    con = _open_db(args.db)
    policies = list(args.policy or [])
    if args.dry_run:
        preview = preview_reaudit(
            con,
            policies or None,
            since=args.since,
            until=args.until,
            include_dependents=not args.no_dependents,
            policies_path=args.policies,
            deps_path=args.deps,
            sync=False,
        )
        if args.json:
            print(json.dumps(preview.to_dict(), indent=2, default=str))
        else:
            print(
                f"re-audit preview: calls={preview.affected_calls} "
                f"pairs={preview.affected_pair_count} estimated_llm_calls={preview.estimated_llm_calls}"
            )
            print("affected policies:", ", ".join(preview.affected_policies) or "none")
            if preview.bumped_versions:
                print("bumped dependents:", preview.bumped_versions)
            for call_id, policy_id in preview.pairs[:50]:
                print(f"  {call_id}  {policy_id}")
            if len(preview.pairs) > 50:
                print(f"  ... and {len(preview.pairs) - 50} more pair(s)")
        return 0

    client = _build_client(args.client, args.model)
    result = run_reaudit(
        con,
        policies or None,
        since=args.since,
        until=args.until,
        include_dependents=not args.no_dependents,
        rate_limit=args.rate_limit,
        llm_client=client,
        policies_path=args.policies,
        deps_path=args.deps,
        prompt_style=args.prompt_style,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, default=str))
    else:
        print(
            f"re-audit job {result.job_id}: status={result.status} "
            f"done={result.done}/{result.total} failed={result.failed}"
        )
        if result.errors:
            for error in result.errors[:20]:
                print("  error:", error)
    return 0 if result.ok else 1


def cmd_replay_dlq(args: argparse.Namespace) -> int:
    con = _open_db(args.db)
    client = _build_client(args.client, args.model)
    config = AuditConfig(
        worker_count=args.workers,
        max_retries=args.max_retries,
        enable_reconcile_loop=False,
        enable_dlq_replay_loop=False,
    )
    pool = AuditWorkerPool(con, policies=load_policies(), llm_client=client, config=config)

    async def _run() -> tuple[int, list[Any]]:
        escalated = resilience.escalate_aged_dlq(
            con,
            max_replays=args.max_replays,
            max_age_hours=args.max_age_hours,
        )
        replayed = resilience.replay_dlq(
            con,
            pool.queue,
            breaker=pool.breaker,
            max_items=args.limit,
        )
        await pool.start(recover=False)
        await pool.queue.join()
        outcomes = list(pool.outcomes.values())
        await pool.stop()
        return escalated + replayed, outcomes

    count, outcomes = asyncio.run(_run())
    print(f"replayed {count} DLQ item(s); processed={len(outcomes)}")
    return 0


def cmd_reconcile(args: argparse.Namespace) -> int:
    con = _open_db(args.db)
    from .audit import reconcile_once

    report = reconcile_once(
        con,
        queue=None,
        stuck_timeout_s=args.stuck_timeout,
        require_all_terminal=args.require_all_terminal,
        raise_on_error=False,
    )
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(
            f"reconciliation: reconciled={report.get('reconciled')} "
            f"calls={report.get('total_calls')} ledger={report.get('total_ledger')} "
            f"terminal={report.get('terminal_count')} non_terminal={report.get('non_terminal_count')} "
            f"unaccounted={report.get('unaccounted_count')} "
            f"dlq_unresolved={report.get('dlq_unresolved_count')}"
        )
        stuck = report.get("stuck_call_ids") or []
        if stuck:
            print(f"stuck calls ({len(stuck)}):", ", ".join(stuck[:50]))
    return 0 if report.get("reconciled") else 1


def cmd_purge(args: argparse.Namespace) -> int:
    con = _open_db(args.db)
    result = purge_expired(
        con,
        as_of=args.as_of,
        dry_run=args.dry_run,
        retention_path=args.retention,
    )
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        mode = "would purge" if result["dry_run"] else "purged"
        print(
            f"{mode} transcripts={result['transcripts_deleted']} "
            f"verdicts={result['verdicts_deleted']} "
            f"held_calls={result['calls_held']} as_of={result['as_of']}"
        )
        if result["verdicts_by_policy"]:
            print("verdicts by policy:", result["verdicts_by_policy"])
        if result["held_reason_counts"]:
            print("holds:", result["held_reason_counts"])
    return 0


def _forward_main(module: Any, argv: Sequence[str]) -> int:
    old_argv = sys.argv
    sys.argv = [module.__name__.split(".")[-1], *argv]
    try:
        module.main()
    finally:
        sys.argv = old_argv
    return 0


def cmd_loadtest(args: argparse.Namespace) -> int:
    from . import loadtest

    return _forward_main(loadtest, list(getattr(args, "loadtest_args", []) or []))


def cmd_eval(args: argparse.Namespace) -> int:
    from . import benchmark

    return _forward_main(benchmark, list(getattr(args, "eval_args", []) or []))


def cmd_ui(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        print("uvicorn is not installed; install the UI extra to run the web UI.", file=sys.stderr)
        return 1
    try:
        uvicorn.run("ui.app:app", host=args.host, port=args.port, reload=args.reload)
    except Exception as exc:
        print(f"Could not start the web UI: {exc}", file=sys.stderr)
        return 1
    return 0


# ------------------------------------------------------------------ parser
def _add_audit_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--db", default=DEFAULT_DB)
    parser.add_argument("--call-id", action="append", help="audit only this call (repeatable)")
    parser.add_argument("--since", help="only calls started at/after this timestamp/date")
    parser.add_argument("--until", help="only calls started at/before this timestamp/date")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--client", default="auto", help="auto | openai | anthropic | gemini | aicredits | heuristic | replay | stub")
    parser.add_argument("--model", default="")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--sample-rate", type=float, default=0.0)
    parser.add_argument("--max-retries", type=int, default=0)
    parser.add_argument("--json", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Post-call compliance auditor")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="audit calls and print the operational summary")
    _add_audit_arguments(run)
    run.add_argument("--sample-stats", default=str(DEFAULT_BENCHMARK_RESULTS))
    run.set_defaults(func=cmd_run)

    seed = sub.add_parser("seed", help="seed the database from CSV/synthetic inputs")
    seed.set_defaults(func=cmd_seed)

    audit = sub.add_parser("audit", help="audit calls already present in the database")
    _add_audit_arguments(audit)
    audit.set_defaults(func=cmd_audit)

    reaudit = sub.add_parser("reaudit", help="re-audit calls for selected/changed policies")
    reaudit.add_argument("--db", default=DEFAULT_DB)
    reaudit.add_argument("--policy", action="append", default=[], help="policy id (repeatable)")
    reaudit.add_argument("--since", help="only calls started at/after this timestamp/date")
    reaudit.add_argument("--until", help="only calls started at/before this timestamp/date")
    reaudit.add_argument("--no-dependents", action="store_true", help="do not include dependent policies")
    reaudit.add_argument("--dry-run", action="store_true")
    reaudit.add_argument("--rate-limit", type=float, default=None, help="max re-audited calls per second")
    reaudit.add_argument("--client", default="auto")
    reaudit.add_argument("--model", default="")
    reaudit.add_argument("--policies", default=str(DEFAULT_POLICIES_PATH))
    reaudit.add_argument("--deps", default=str(DEFAULT_DEPS_PATH))
    reaudit.add_argument("--prompt-style", default="grouped", choices=("per_policy", "grouped", "all_in_one"))
    reaudit.add_argument("--json", action="store_true")
    reaudit.set_defaults(func=cmd_reaudit)

    replay = sub.add_parser("replay-dlq", help="escalate/replay dead-letter items")
    replay.add_argument("--db", default=DEFAULT_DB)
    replay.add_argument("--limit", type=int, default=None)
    replay.add_argument("--workers", type=int, default=10)
    replay.add_argument("--max-retries", type=int, default=0)
    replay.add_argument("--max-replays", type=int, default=3)
    replay.add_argument("--max-age-hours", type=float, default=24.0)
    replay.add_argument("--client", default="auto")
    replay.add_argument("--model", default="")
    replay.set_defaults(func=cmd_replay_dlq)

    reconcile = sub.add_parser("reconcile", help="run one reconciliation pass")
    reconcile.add_argument("--db", default=DEFAULT_DB)
    reconcile.add_argument("--stuck-timeout", type=int, default=600)
    reconcile.add_argument("--require-all-terminal", action="store_true")
    reconcile.add_argument("--json", action="store_true")
    reconcile.set_defaults(func=cmd_reconcile)

    purge = sub.add_parser("purge", help="apply transcript/verdict retention")
    purge.add_argument("--db", default=DEFAULT_DB)
    purge.add_argument("--as-of", default=None)
    purge.add_argument("--dry-run", action="store_true")
    purge.add_argument("--retention", default=str(DEFAULT_RETENTION_PATH))
    purge.add_argument("--json", action="store_true")
    purge.set_defaults(func=cmd_purge)

    loadtest = sub.add_parser("loadtest", help="run the synthetic load test")
    loadtest.set_defaults(func=cmd_loadtest)

    evaluate = sub.add_parser("eval", help="run the benchmark/evaluation")
    evaluate.set_defaults(func=cmd_eval)

    ui = sub.add_parser("ui", help="start the local web UI")
    ui.add_argument("--host", default="127.0.0.1")
    ui.add_argument("--port", type=int, default=8000)
    ui.add_argument("--reload", action="store_true")
    ui.set_defaults(func=cmd_ui)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    load_env()
    parser = build_parser()
    args, unknown = parser.parse_known_args(argv)
    if unknown:
        forward_attr = {
            "seed": "seed_args",
            "loadtest": "loadtest_args",
            "eval": "eval_args",
        }.get(args.command)
        if forward_attr is None:
            parser.error(f"unrecognized arguments: {' '.join(unknown)}")
        setattr(
            args,
            forward_attr,
            list(getattr(args, forward_attr, []) or []) + list(unknown),
        )
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
