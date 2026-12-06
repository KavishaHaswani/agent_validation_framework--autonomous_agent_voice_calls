import asyncio
from types import SimpleNamespace

from auditor import benchmark
from auditor.llm_client import (
    DEFAULT_AICREDITS_BASE_URL,
    DEFAULT_AICREDITS_MODEL,
    HeuristicMockLLMClient,
)
from auditor.models import VerdictValue
from auditor.rules import load_policies
from synth.benchmark import generate_benchmark


def test_generate_benchmark_writes_labelled_calls(tmp_path):
    path = tmp_path / "bench.jsonl"
    records = generate_benchmark(path, n_calls=5, base_seed=9999)
    assert len(records) == 5
    assert len({record["call_id"] for record in records}) == 5
    assert all("labels" in record for record in records)
    assert path.exists()


def test_build_client_aicredits(monkeypatch):
    monkeypatch.setenv("AICREDITS_API_KEY", "sk-test")
    monkeypatch.delenv("AICREDITS_BASE_URL", raising=False)
    monkeypatch.delenv("AICREDITS_MODEL", raising=False)
    args = SimpleNamespace(
        client="aicredits",
        model="",
        base_url="",
        allow_mock_fallback=False,
    )
    client, model = benchmark._build_client(args)
    assert client.api_key == "sk-test"
    assert client.base_url == DEFAULT_AICREDITS_BASE_URL
    assert model == DEFAULT_AICREDITS_MODEL


def test_build_client_auto_prefers_aicredits(monkeypatch):
    monkeypatch.setenv("AICREDITS_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    monkeypatch.delenv("AICREDITS_BASE_URL", raising=False)
    monkeypatch.delenv("AICREDITS_MODEL", raising=False)
    args = SimpleNamespace(
        client="auto",
        model="",
        base_url="",
        allow_mock_fallback=False,
    )
    client, model = benchmark._build_client(args)
    assert client.base_url == DEFAULT_AICREDITS_BASE_URL
    assert model == DEFAULT_AICREDITS_MODEL


def test_ground_truth_maps_violations_and_unprovable():
    policies = load_policies()
    record = {
        "labels": {
            "expected_terminal": "AUDITED",
            "violations": [{"policy_id": "no_threats"}],
            "unprovable": ["agent_identity_disclosure"],
        }
    }
    truth = benchmark.ground_truth(record, policies)
    assert truth["no_threats"] == VerdictValue.VIOLATION
    assert truth["agent_identity_disclosure"] == VerdictValue.UNPROVABLE
    assert truth["pii_leak"] == VerdictValue.PASS


def test_evaluate_style_smoke(tmp_path):
    path = tmp_path / "bench.jsonl"
    records = generate_benchmark(path, n_calls=3, base_seed=7777)
    policies = load_policies()
    metrics = asyncio.run(
        benchmark.evaluate_style(
            records,
            policies,
            "grouped",
            HeuristicMockLLMClient(),
            sample_rate=0.0,
        )
    )
    assert metrics.style == "grouped"
    assert metrics.calls >= 1
    assert metrics.exact_total == metrics.calls * len(policies)
