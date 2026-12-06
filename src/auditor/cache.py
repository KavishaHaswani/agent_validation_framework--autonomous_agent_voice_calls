"""Persistent LLM cache and latency telemetry backed by SQLite.

The audit database already has WAL mode and busy-timeout settings, so this
module reuses ``db.connect``. It is deliberately provider-agnostic: any
``LLMClient`` can be wrapped in ``CachingLLMClient``.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional

from .db import connect
from .ledger import now_iso
from .llm_client import LLMClient, LLMRequest, LLMResult

CACHE_SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_cache (
  key             TEXT PRIMARY KEY,
  call_id         TEXT,
  model           TEXT,
  prompt_style    TEXT,
  prompt_sha256   TEXT,
  policy_ids_json TEXT,
  versions_json   TEXT,
  response_json   TEXT NOT NULL,
  input_tokens    INTEGER NOT NULL DEFAULT 0,
  output_tokens   INTEGER NOT NULL DEFAULT 0,
  latency_ms      REAL NOT NULL DEFAULT 0,
  hit_count       INTEGER NOT NULL DEFAULT 0,
  created_at      TEXT NOT NULL,
  last_used_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS llm_calls (
  id             INTEGER PRIMARY KEY AUTOINCREMENT,
  key            TEXT,
  call_id        TEXT,
  model          TEXT,
  prompt_style   TEXT,
  scope          TEXT,
  input_tokens   INTEGER NOT NULL DEFAULT 0,
  output_tokens  INTEGER NOT NULL DEFAULT 0,
  latency_ms     REAL NOT NULL DEFAULT 0,
  cached         INTEGER NOT NULL DEFAULT 0,
  error          TEXT,
  created_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_llm_calls_model   ON llm_calls(model);
CREATE INDEX IF NOT EXISTS idx_llm_calls_created ON llm_calls(created_at);
CREATE INDEX IF NOT EXISTS idx_llm_cache_call    ON llm_cache(call_id);
"""


class LLMCache:
    """SQLite-backed response cache plus per-call latency/token telemetry."""

    def __init__(
        self,
        path: str | Path = "data/cache/llm_cache.sqlite",
        *,
        con: Optional[sqlite3.Connection] = None,
        key_mode: str = "call",
    ) -> None:
        if key_mode not in {"call", "content"}:
            raise ValueError("key_mode must be 'call' or 'content'")
        self.key_mode = key_mode
        self._owns_con = con is None
        if con is not None:
            self.con = con
        else:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.con = connect(str(path))
        self.con.executescript(CACHE_SCHEMA)
        self.con.commit()

    def _key(self, request: LLMRequest) -> str:
        return request.content_cache_key if self.key_mode == "content" else request.cache_key

    def get(self, request: LLMRequest) -> Optional[LLMResult]:
        key = self._key(request)
        row = self.con.execute(
            "SELECT response_json FROM llm_cache WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        result = LLMResult.from_dict(json.loads(row[0]))
        result.cached = True
        result.latency_ms = 0.0
        self.con.execute(
            "UPDATE llm_cache SET hit_count = hit_count + 1, last_used_at = ? WHERE key = ?",
            (now_iso(), key),
        )
        self.con.commit()
        return result

    def put(self, request: LLMRequest, result: LLMResult) -> None:
        now = now_iso()
        key = self._key(request)
        self.con.execute(
            "INSERT OR REPLACE INTO llm_cache "
            "(key, call_id, model, prompt_style, prompt_sha256, policy_ids_json, "
            " versions_json, response_json, input_tokens, output_tokens, latency_ms, "
            " hit_count, created_at, last_used_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                key,
                request.call_id,
                result.model or request.model,
                request.prompt_style,
                request.prompt_sha256,
                json.dumps(list(request.policy_ids)),
                json.dumps(request.policy_versions, sort_keys=True),
                json.dumps(result.to_dict()),
                int(result.input_tokens),
                int(result.output_tokens),
                float(result.latency_ms),
                0,
                now,
                now,
            ),
        )
        self.con.commit()

    def record_call(
        self,
        request: LLMRequest,
        result: Optional[LLMResult] = None,
        *,
        cached: bool = False,
        error: Optional[str] = None,
        latency_ms: Optional[float] = None,
    ) -> None:
        key = self._key(request)
        latency = latency_ms
        if latency is None:
            latency = float(result.latency_ms) if result is not None else 0.0
        self.con.execute(
            "INSERT INTO llm_calls "
            "(key, call_id, model, prompt_style, scope, input_tokens, output_tokens, "
            " latency_ms, cached, error, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                key,
                request.call_id,
                result.model if result is not None else request.model,
                request.prompt_style,
                request.scope,
                int(result.input_tokens) if result is not None else 0,
                int(result.output_tokens) if result is not None else 0,
                float(latency or 0.0),
                1 if cached else 0,
                error,
                now_iso(),
            ),
        )
        self.con.commit()

    def stats(self) -> dict[str, Any]:
        total, hits, errors = self.con.execute(
            "SELECT COUNT(*), COALESCE(SUM(cached), 0), "
            "COALESCE(SUM(CASE WHEN error IS NOT NULL THEN 1 ELSE 0 END), 0) "
            "FROM llm_calls"
        ).fetchone()
        token_row = self.con.execute(
            "SELECT COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0) "
            "FROM llm_calls WHERE cached = 0 AND error IS NULL"
        ).fetchone()
        latencies = [
            row[0]
            for row in self.con.execute(
                "SELECT latency_ms FROM llm_calls "
                "WHERE cached = 0 AND error IS NULL ORDER BY latency_ms"
            ).fetchall()
        ]

        def percentile(fraction: float) -> float:
            if not latencies:
                return 0.0
            return float(latencies[min(len(latencies) - 1, int(len(latencies) * fraction))])

        by_model = {
            row[0] or "unknown": {
                "calls": row[1],
                "input_tokens": row[2] or 0,
                "output_tokens": row[3] or 0,
                "avg_latency_ms": round(row[4] or 0.0, 3),
            }
            for row in self.con.execute(
                "SELECT model, COUNT(*), SUM(input_tokens), SUM(output_tokens), AVG(latency_ms) "
                "FROM llm_calls WHERE cached = 0 AND error IS NULL GROUP BY model"
            ).fetchall()
        }
        return {
            "total_calls": total,
            "cache_hits": hits,
            "cache_hit_rate": round(hits / total, 4) if total else 0.0,
            "errors": errors,
            "uncached_calls": total - hits - errors,
            "input_tokens": token_row[0],
            "output_tokens": token_row[1],
            "avg_latency_ms": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
            "p50_latency_ms": round(percentile(0.50), 3),
            "p95_latency_ms": round(percentile(0.95), 3),
            "p99_latency_ms": round(percentile(0.99), 3),
            "by_model": by_model,
        }

    def close(self) -> None:
        if self._owns_con:
            self.con.close()

    def __enter__(self) -> "LLMCache":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class CachingLLMClient(LLMClient):
    """Wrap an LLM client with persistent response caching and telemetry."""

    def __init__(self, inner: LLMClient, cache: LLMCache) -> None:
        self.inner = inner
        self.cache = cache
        self.model_id = inner.model_id

    async def complete(self, request: LLMRequest) -> LLMResult:
        try:
            cached = self.cache.get(request)
        except Exception:
            # A corrupt cache row must not take the audit down; treat it as a miss.
            cached = None
        if cached is not None:
            self.cache.record_call(request, cached, cached=True, latency_ms=0.0)
            return cached

        started = time.perf_counter()
        try:
            result = await self.inner.complete(request)
        except Exception as exc:
            self.cache.record_call(
                request,
                None,
                cached=False,
                error=f"{type(exc).__name__}: {exc}",
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )
            raise
        self.cache.put(request, result)
        self.cache.record_call(request, result, cached=False)
        return result

    async def close(self) -> None:
        close = getattr(self.inner, "close", None)
        if close is not None:
            await close()
        self.cache.close()

    async def __aenter__(self) -> "CachingLLMClient":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()


def make_cached_client(
    inner: LLMClient, cache_path: str | Path, *, key_mode: str = "call"
) -> CachingLLMClient:
    return CachingLLMClient(inner, LLMCache(cache_path, key_mode=key_mode))


def main() -> None:
    parser = argparse.ArgumentParser(description="Show LLM cache and latency stats")
    parser.add_argument("--db", default="data/cache/llm_cache.sqlite")
    args = parser.parse_args()
    with LLMCache(args.db) as cache:
        print(json.dumps(cache.stats(), indent=2))


if __name__ == "__main__":
    main()
