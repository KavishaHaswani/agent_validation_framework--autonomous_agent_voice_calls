import asyncio
import json

import httpx
import pytest

from auditor.llm_client import (
    AnthropicLLMClient,
    DEFAULT_AICREDITS_BASE_URL,
    DEFAULT_AICREDITS_MODEL,
    HeuristicMockLLMClient,
    LLMError,
    LLMRequest,
    LLMResult,
    LLMParseError,
    LLMRateLimitError,
    LLMTimeoutError,
    OpenAICompatibleLLMClient,
    PolicyVerdict,
    ReplayMockLLMClient,
    StubLoadTestLLMClient,
    make_cache_key,
    make_client,
    parse_llm_json,
)
from auditor.models import VerdictValue


def request(prompt="hello", style="grouped", model="heuristic-mock-v1"):
    return LLMRequest(
        call_id="c1",
        prompt=prompt,
        policy_ids=("no_threats",),
        policy_versions={"no_threats": 1},
        model=model,
        prompt_style=style,
    )


def test_cache_key_is_deterministic_and_model_sensitive():
    kwargs = dict(
        call_id="c1",
        prompt="same prompt",
        policy_ids=["no_threats"],
        policy_versions={"no_threats": 1},
        model="m1",
        prompt_style="grouped",
    )
    assert make_cache_key(**kwargs) == make_cache_key(**kwargs)
    assert make_cache_key(**kwargs) != make_cache_key(**{**kwargs, "model": "m2"})
    assert make_cache_key(**kwargs) != make_cache_key(**{**kwargs, "prompt": "other"})


def test_parse_llm_json_accepts_fenced_json_and_flat_verdict():
    raw = '```json\n{"policy_id":"no_threats","verdict":"VIOLATION","evidence":"pay or else"}\n```'
    verdicts = parse_llm_json(raw, expected_policy_ids=["no_threats"], require_all=True)
    assert verdicts[0].verdict == VerdictValue.VIOLATION
    assert verdicts[0].evidence == "pay or else"


def test_parse_llm_json_rejects_bad_verdict_and_missing_policy():
    with pytest.raises(LLMParseError):
        parse_llm_json('{"verdicts":[{"policy_id":"no_threats","verdict":"MAYBE"}]}')
    with pytest.raises(LLMParseError):
        parse_llm_json(
            '{"verdicts":[{"policy_id":"no_threats","verdict":"PASS"}]}',
            expected_policy_ids=["no_threats", "pii_leak"],
            require_all=True,
        )


def test_replay_client_roundtrip(tmp_path):
    path = tmp_path / "fixtures.jsonl"
    req = request()
    recorder = ReplayMockLLMClient(path, fallback=HeuristicMockLLMClient(), record=True)
    result = asyncio.run(recorder.complete(req))
    recorder.save()
    assert path.exists()

    replay = ReplayMockLLMClient(path)
    cached = asyncio.run(replay.complete(req))
    assert cached.cached is True
    assert cached.verdict == result.verdict
    assert replay.model_id == "heuristic-mock-v1"


def test_replay_missing_fixture_raises(tmp_path):
    client = ReplayMockLLMClient(tmp_path / "missing.jsonl")
    with pytest.raises(Exception):
        asyncio.run(client.complete(request(prompt="unrecorded")))


def test_stub_fast_time_mode_and_rate_limit():
    async def run():
        stub = StubLoadTestLLMClient(
            latency_mode="lognormal",
            mean_latency_s=2.0,
            time_scale=0.0001,
            rate_limit_rate=0.0,
        )
        prompt = "<transcript>\n[T0] agent (0.00-1.00s): Thank you.\n</transcript>"
        result = await stub.complete(request(prompt=prompt))
        assert result.verdict == VerdictValue.PASS

    asyncio.run(run())

    async def rate_limited():
        stub = StubLoadTestLLMClient(rate_limit_rate=1.0, mean_latency_s=0.0)
        await stub.complete(request())

    with pytest.raises(LLMRateLimitError):
        asyncio.run(rate_limited())


def test_stub_timeout_injection():
    async def run():
        stub = StubLoadTestLLMClient(timeout_rate=1.0, mean_latency_s=0.0)
        await stub.complete(request())

    with pytest.raises(LLMTimeoutError):
        asyncio.run(run())


def test_anthropic_without_key_raises():
    client = AnthropicLLMClient(api_key="")
    with pytest.raises(LLMError):
        asyncio.run(client.complete(request()))


def test_llm_result_flat_accessors():
    result = LLMResult(verdicts=[PolicyVerdict("p", VerdictValue.VIOLATION, "q")])
    assert result.verdict == VerdictValue.VIOLATION
    assert result.evidence == "q"
    assert result["policy_id"] == "p"


def _openai_payload(policy_id="no_threats", verdict="VIOLATION", evidence="pay today"):
    return {
        "verdicts": [
            {
                "policy_id": policy_id,
                "verdict": verdict,
                "evidence": evidence,
                "turn": 0,
                "confidence": 0.9,
                "reason": "test",
            }
        ]
    }


def test_openai_compatible_client_parses_json_and_usage():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert request.headers["authorization"] == "Bearer test-key"
        assert body["temperature"] == 0.0
        assert body["response_format"]["type"] == "json_schema"
        return httpx.Response(
            200,
            json={
                "model": "gpt-test",
                "choices": [{"message": {"content": json.dumps(_openai_payload())}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            },
        )

    async def run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        llm = OpenAICompatibleLLMClient(
            provider="openai", api_key="test-key", model="gpt-test", client=client
        )
        result = await llm.complete(request())
        assert result.verdict == VerdictValue.VIOLATION
        assert result.evidence == "pay today"
        assert result.input_tokens == 100
        assert result.output_tokens == 20
        assert result.model == "gpt-test"
        assert result.latency_ms >= 0.0

    asyncio.run(run())


def test_openai_compatible_falls_back_to_json_object_and_max_completion_tokens():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        response_format = (body.get("response_format") or {}).get("type")
        seen.append((response_format, "max_tokens" in body, "max_completion_tokens" in body))
        if response_format == "json_schema":
            return httpx.Response(400, json={"error": {"message": "json_schema unsupported"}})
        if "max_tokens" in body:
            return httpx.Response(
                400,
                json={"error": {"message": "max_tokens unsupported; use max_completion_tokens"}},
            )
        return httpx.Response(
            200,
            json={
                "model": "gemini-test",
                "choices": [{"message": {"content": json.dumps(_openai_payload(verdict="PASS", evidence=""))}}],
                "usage": {"input_tokens": 50, "output_tokens": 10},
            },
        )

    async def run():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        llm = OpenAICompatibleLLMClient(
            provider="gemini", api_key="test-key", model="gemini-test", client=client
        )
        result = await llm.complete(request())
        assert result.verdict == VerdictValue.PASS
        assert result.input_tokens == 50
        assert result.output_tokens == 10

    asyncio.run(run())
    assert ("json_schema", True, False) in seen
    assert ("json_object", True, False) in seen
    assert ("json_object", False, True) in seen


def test_openai_compatible_without_key_raises():
    llm = OpenAICompatibleLLMClient(provider="openai", api_key="")
    with pytest.raises(LLMError):
        asyncio.run(llm.complete(request()))


def test_make_client_provider_names():
    assert isinstance(make_client("openai", api_key="x"), OpenAICompatibleLLMClient)
    assert make_client("gemini", api_key="x").provider == "gemini"
    assert make_client("chatgpt", api_key="x").provider == "openai"


def test_make_client_aicredits_defaults(monkeypatch):
    monkeypatch.delenv("AICREDITS_API_KEY", raising=False)
    monkeypatch.delenv("AICREDITS_BASE_URL", raising=False)
    monkeypatch.delenv("AICREDITS_MODEL", raising=False)
    client = make_client("aicredits", api_key="sk-test")
    assert isinstance(client, OpenAICompatibleLLMClient)
    assert client.provider == "openai"
    assert client.base_url == DEFAULT_AICREDITS_BASE_URL
    assert client.model_id == DEFAULT_AICREDITS_MODEL
    assert client.api_key == "sk-test"
