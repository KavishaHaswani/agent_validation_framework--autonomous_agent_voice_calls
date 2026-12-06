import asyncio
from dataclasses import replace

import pytest

from auditor import db
from auditor.cache import CachingLLMClient, LLMCache
from auditor.funnel import FunnelResult, persist_verdicts
from auditor.llm_client import LLMClient, LLMError, LLMRequest, LLMResult, PolicyVerdict
from auditor.models import VerdictResult, VerdictValue


def request():
    return LLMRequest(
        call_id="c1",
        prompt="prompt",
        policy_ids=("no_threats",),
        policy_versions={"no_threats": 1},
        model="fake-model",
        prompt_style="grouped",
        scope="local_segment",
    )


def result():
    return LLMResult(
        verdicts=[PolicyVerdict("no_threats", VerdictValue.VIOLATION, "pay today")],
        input_tokens=10,
        output_tokens=5,
        latency_ms=12.5,
        model="fake-model",
    )


class CountingClient(LLMClient):
    model_id = "fake-model"

    def __init__(self):
        self.calls = 0

    async def complete(self, req):
        self.calls += 1
        return result()


class FailingClient(LLMClient):
    model_id = "fake-model"

    async def complete(self, req):
        raise LLMError("provider down")


def test_cache_roundtrip_and_stats(tmp_path):
    cache = LLMCache(tmp_path / "cache.sqlite")
    req = request()
    res = result()
    cache.put(req, res)

    hit = cache.get(req)
    assert hit is not None
    assert hit.verdict == VerdictValue.VIOLATION
    assert hit.cached is True
    assert hit.latency_ms == 0.0

    cache.record_call(req, res, cached=False)
    cache.record_call(req, hit, cached=True)
    stats = cache.stats()
    assert stats["total_calls"] == 2
    assert stats["cache_hits"] == 1
    assert stats["cache_hit_rate"] == 0.5
    assert stats["uncached_calls"] == 1
    assert stats["input_tokens"] == 10
    assert stats["output_tokens"] == 5
    assert stats["avg_latency_ms"] == 12.5
    cache.close()


def test_cache_persists_across_instances(tmp_path):
    path = tmp_path / "cache.sqlite"
    req = request()
    first = LLMCache(path)
    first.put(req, result())
    first.close()

    second = LLMCache(path)
    hit = second.get(req)
    assert hit is not None
    assert hit.verdict == VerdictValue.VIOLATION
    second.close()


def test_caching_client_avoids_second_inner_call(tmp_path):
    inner = CountingClient()
    cache = LLMCache(tmp_path / "cache.sqlite")
    client = CachingLLMClient(inner, cache)

    first = asyncio.run(client.complete(request()))
    second = asyncio.run(client.complete(request()))

    assert inner.calls == 1
    assert first.cached is False
    assert second.cached is True
    stats = cache.stats()
    assert stats["total_calls"] == 2
    assert stats["cache_hits"] == 1
    cache.close()


def test_caching_client_records_errors(tmp_path):
    cache = LLMCache(tmp_path / "cache.sqlite")
    client = CachingLLMClient(FailingClient(), cache)
    with pytest.raises(LLMError):
        asyncio.run(client.complete(request()))
    stats = cache.stats()
    assert stats["errors"] == 1
    assert stats["total_calls"] == 1
    cache.close()


def test_persist_verdicts_writes_latency(tmp_path):
    con = db.connect(str(tmp_path / "audit.sqlite"))
    db.init_schema(con)
    con.execute("INSERT INTO calls (call_id, source) VALUES ('c1', 'synthetic')")
    con.execute(
        "INSERT INTO policies (policy_id, version, type, text, active_from) "
        "VALUES ('no_threats', 1, 'local', 'no threats', '2026-01-01')"
    )
    verdict = VerdictResult(
        call_id="c1",
        policy_id="no_threats",
        policy_version=1,
        model="fake-model",
        verdict=VerdictValue.PASS,
        latency_ms=12.5,
    )
    funnel_result = FunnelResult(
        call_id="c1", prompt_style="grouped", verdicts={"no_threats": verdict}
    )
    assert persist_verdicts(con, funnel_result) == 1
    row = con.execute(
        "SELECT latency_ms FROM verdicts WHERE call_id='c1' AND policy_id='no_threats'"
    ).fetchone()
    assert row[0] == 12.5
    con.close()


def test_content_key_mode_dedupes_across_calls(tmp_path):
    cache = LLMCache(tmp_path / "cache.sqlite", key_mode="content")
    first = request()
    second = replace(first, call_id="c2")
    cache.put(first, result())
    hit = cache.get(second)
    assert hit is not None
    assert hit.verdict == VerdictValue.VIOLATION
    cache.close()


def test_invalid_cache_key_mode_rejected(tmp_path):
    with pytest.raises(ValueError):
        LLMCache(tmp_path / "cache.sqlite", key_mode="unknown")
