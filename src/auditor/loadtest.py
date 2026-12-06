"""Reproducible stub load test for the 100k-call throughput target.

Example:
    PYTHONPATH=src python -m auditor.loadtest --n 100000 --concurrency 1000
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import asdict, dataclass
from typing import Optional

from . import db, ledger, resilience
from .audit import AuditConfig, run_audit_batch
from .ingest import ingest_call
from .llm_client import HeuristicMockLLMClient, LLMClient, LLMRequest, StubLoadTestLLMClient
from synth.inject import generate_calls

SAMPLE_PROMPT = "<transcript>\n[T0] agent (0.00-1.00s): Thank you.\n</transcript>"


@dataclass
class LoadTestResult:
    n: int
    concurrency: int
    wall_s: float
    throughput_per_s: float
    ok: int
    errors: int
    error_rate: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    pipeline_calls: int = 0
    dlq_size: int = 0
    dlq_replayed: int = 0
    dlq_recovered: int = 0
    ledger_total: int = 0
    ledger_terminal: int = 0
    reconciled: bool = False
    pipeline_wall_s: float = 0.0
    pipeline_throughput_per_s: float = 0.0


async def run_load_test(
    n: int = 100_000,
    concurrency: int = 1000,
    *,
    client: Optional[LLMClient] = None,
    timeout_rate: float = 0.05,
    rate_limit_rate: float = 0.05,
    mean_latency_s: float = 1.0,
    time_scale: float = 0.001,
    latency_mode: str = "lognormal",
    seed: int = 42,
    pipeline_smoke: bool = True,
    pipeline_n: int = 200,
) -> LoadTestResult:
    client = client or StubLoadTestLLMClient(
        latency_mode=latency_mode,
        mean_latency_s=mean_latency_s,
        time_scale=time_scale,
        timeout_rate=timeout_rate,
        rate_limit_rate=rate_limit_rate,
        seed=seed,
    )
    semaphore = asyncio.Semaphore(max(1, concurrency))
    latencies: list[float] = []
    ok = 0
    errors = 0

    async def one(index: int) -> None:
        nonlocal ok, errors
        async with semaphore:
            request = LLMRequest(
                call_id=f"load-{index}",
                prompt=SAMPLE_PROMPT,
                policy_ids=("no_threats",),
                policy_versions={"no_threats": 1},
                model=client.model_id,
                prompt_style="grouped",
            )
            started = time.perf_counter()
            try:
                await client.complete(request)
                ok += 1
            except Exception:
                errors += 1
            latencies.append((time.perf_counter() - started) * 1000.0)

    started = time.perf_counter()
    await asyncio.gather(*(one(index) for index in range(n)))
    wall = time.perf_counter() - started
    latencies.sort()

    def percentile(fraction: float) -> float:
        if not latencies:
            return 0.0
        return latencies[min(len(latencies) - 1, int(len(latencies) * fraction))]

    pipeline = (
        await run_pipeline_smoke(n=pipeline_n, seed=seed)
        if pipeline_smoke
        else {}
    )
    return LoadTestResult(
        n=n,
        concurrency=concurrency,
        wall_s=round(wall, 3),
        throughput_per_s=round(n / wall, 1) if wall else 0.0,
        ok=ok,
        errors=errors,
        error_rate=round(errors / n, 4) if n else 0.0,
        p50_ms=round(percentile(0.50), 2),
        p95_ms=round(percentile(0.95), 2),
        p99_ms=round(percentile(0.99), 2),
        **pipeline,
    )


async def run_pipeline_smoke(
    n: int = 200,
    *,
    concurrency: int = 50,
    seed: int = 42,
) -> dict[str, object]:
    """Exercise the real audit pipeline, DLQ replay, and reconciliation.

    The 100k phase above measures provider-facing async concurrency.  This
    bounded phase proves the same process can persist calls, survive injected
    LLM failures, replay the DLQ, and finish with a reconciled ledger.
    """
    started = time.perf_counter()
    calls = generate_calls(max(0, int(n)), seed=seed)
    con = db.connect(":memory:")
    db.init_schema(con)
    for call in calls:
        ingest_call(con, call)
    ids = [str(call["call_id"]) for call in calls]
    config = AuditConfig(
        worker_count=max(1, min(int(concurrency), max(1, len(ids)))),
        max_retries=0,
        base_delay_s=0.0,
        max_delay_s=0.0,
        clear_pass_sample_rate=0.2,
        enable_reconcile_loop=False,
        enable_dlq_replay_loop=False,
    )
    failing = StubLoadTestLLMClient(
        latency_mode="fixed",
        mean_latency_s=0.0,
        time_scale=0.0,
        timeout_rate=0.05,
        rate_limit_rate=0.05,
        seed=seed,
    )
    if ids:
        await run_audit_batch(con, ids, llm_client=failing, config=config)

    dlq_size = con.execute(
        "SELECT COUNT(*) FROM dlq_items WHERE status IN ('PENDING','AGED_REVIEW')"
    ).fetchone()[0]
    queue: asyncio.Queue = asyncio.Queue()
    replayed = resilience.replay_dlq(con, queue, breaker=resilience.CircuitBreaker())
    replay_ids = [queue.get_nowait() for _ in range(queue.qsize())]
    if replay_ids:
        await run_audit_batch(con, replay_ids, llm_client=HeuristicMockLLMClient(), config=config)

    report = ledger.reconcile(con, require_all_terminal=True)
    recovered = con.execute(
        "SELECT COUNT(*) FROM dlq_items WHERE status = 'RECOVERED'"
    ).fetchone()[0]
    wall = time.perf_counter() - started
    return {
        "pipeline_calls": len(ids),
        "dlq_size": int(dlq_size),
        "dlq_replayed": int(replayed),
        "dlq_recovered": int(recovered),
        "ledger_total": int(report["total_ledger"]),
        "ledger_terminal": int(report["terminal_count"]),
        "reconciled": bool(report["reconciled"]),
        "pipeline_wall_s": round(wall, 3),
        "pipeline_throughput_per_s": round(len(ids) / wall, 1) if wall else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=100_000)
    parser.add_argument("--concurrency", type=int, default=1000)
    parser.add_argument("--timeout-rate", type=float, default=0.05)
    parser.add_argument("--rate-limit-rate", type=float, default=0.05)
    parser.add_argument("--mean-latency", type=float, default=1.0)
    parser.add_argument("--time-scale", type=float, default=0.001)
    parser.add_argument("--latency-mode", default="lognormal")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pipeline-n", type=int, default=200, help="bounded real-pipeline/DLQ smoke size")
    parser.add_argument("--no-pipeline-smoke", action="store_true")
    args = parser.parse_args()
    result = asyncio.run(
        run_load_test(
            n=args.n,
            concurrency=args.concurrency,
            timeout_rate=args.timeout_rate,
            rate_limit_rate=args.rate_limit_rate,
            mean_latency_s=args.mean_latency,
            time_scale=args.time_scale,
            latency_mode=args.latency_mode,
            seed=args.seed,
            pipeline_smoke=not args.no_pipeline_smoke,
            pipeline_n=args.pipeline_n,
        )
    )
    print(json.dumps(asdict(result), indent=2))


if __name__ == "__main__":
    main()
