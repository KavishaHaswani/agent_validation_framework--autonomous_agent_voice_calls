import asyncio
import json

import pytest

from auditor import funnel
from auditor.asr_signals import analyze_call
from auditor.llm_client import LLMClient, LLMResult, PolicyVerdict
from auditor.models import VerdictValue
from auditor.prompts import PromptItem, build_prompts
from auditor.rules import load_policies


def turn(speaker, text, start=0.0, end=4.0, **overrides):
    payload = {
        "speaker": speaker,
        "text": text,
        "start": start,
        "end": end,
        "asr_conf": 0.95,
        "lang": "en",
        "lang_prob": 0.99,
        "no_speech_prob": 0.01,
        "compression_ratio": 1.6,
    }
    payload.update(overrides)
    return payload


def call(turns, *, call_id="c_test", metadata=None):
    return {
        "call_id": call_id,
        "metadata": metadata or {"started_at": "2026-11-10T10:00:00", "lender": "Acme"},
        "turns": turns,
    }


class FakeLLM(LLMClient):
    model_id = "fake-llm"

    def __init__(self, verdicts_by_policy, evidence=None):
        self.verdicts_by_policy = verdicts_by_policy
        self.evidence = evidence or {}
        self.calls = 0

    async def complete(self, request):
        self.calls += 1
        verdicts = []
        for policy_id in request.policy_ids:
            verdict = self.verdicts_by_policy.get(policy_id, VerdictValue.PASS)
            verdicts.append(
                PolicyVerdict(
                    policy_id=policy_id,
                    verdict=verdict,
                    evidence=self.evidence.get(policy_id),
                )
            )
        return LLMResult(verdicts=verdicts, input_tokens=10, output_tokens=5, model=self.model_id)


def test_verify_evidence_exact_normalized_and_ungrounded():
    record = call([turn("agent", "If you don't pay, we will send people to your house.")])
    grounded, evidence, index, _, _ = funnel.verify_evidence(
        record, "we will send people to your house"
    )
    assert grounded is True
    assert evidence == "we will send people to your house"
    assert index == 0

    grounded, _, index, _, _ = funnel.verify_evidence(
        record, "IF YOU DON'T PAY, WE WILL SEND PEOPLE TO YOUR HOUSE."
    )
    assert grounded is True
    assert index == 0

    grounded, _, _, _, _ = funnel.verify_evidence(record, "a quote that is not present")
    assert grounded is False


def test_select_work_sends_only_uncertain_and_samples():
    policies = load_policies()
    record = call(
        [
            turn("agent", "Hello, this is Asha, an automated voice assistant from Acme."),
            turn("agent", "People tend to get very uncomfortable when their neighbours start asking questions.", start=4, end=8),
        ]
    )
    items, resolved = funnel.select_work(
        record, policies, asr_report=analyze_call(record), config=funnel.FunnelConfig(clear_pass_sample_rate=0.0)
    )
    assert "no_threats" not in resolved  # it is uncertain, so it goes to the LLM
    no_threats = [item for item in items if item.policy.policy_id == "no_threats"]
    assert len(no_threats) == 1
    assert no_threats[0].kind == "uncertain"
    assert no_threats[0].turn_indices == (1,)
    # With sampling disabled, no CLEAR_PASS policy is sent to the LLM.
    assert all(item.kind == "uncertain" for item in items)


def test_clear_violation_is_never_sent_to_llm():
    policies = load_policies()
    record = call([turn("agent", "If you don't pay, we will send people to your house.")])
    items, resolved = funnel.select_work(
        record, policies, asr_report=analyze_call(record), config=funnel.FunnelConfig(clear_pass_sample_rate=0.0)
    )
    assert resolved["no_threats"].verdict == VerdictValue.VIOLATION
    assert not any(item.policy.policy_id == "no_threats" for item in items)


def test_prompt_styles_bundle_counts():
    policies = load_policies()
    record = call([turn("agent", "Hello.")])
    items = [
        PromptItem(policies["no_threats"], "local", (0,)),
        PromptItem(policies["pii_leak"], "local", (0,)),
        PromptItem(policies["agent_identity_disclosure"], "call", ()),
    ]
    assert len(build_prompts("per_policy", record, items)) == 3
    grouped = build_prompts("grouped", record, items)
    assert len(grouped) == 2
    assert {bundle.scope for bundle in grouped} == {"local_segment", "call_level"}
    assert len(build_prompts("all_in_one", record, items)) == 1


def test_ungrounded_llm_violation_is_downgraded():
    policies = load_policies()
    record = call(
        [
            turn("agent", "Hello, this is Asha, an automated voice assistant from Acme."),
            turn("agent", "People tend to get very uncomfortable when their neighbours start asking questions.", start=4, end=8),
        ]
    )
    client = FakeLLM(
        {"no_threats": VerdictValue.VIOLATION},
        evidence={"no_threats": "a quote that is not in the transcript"},
    )
    result = funnel.run_funnel_sync(record, policies, client, funnel.FunnelConfig(prompt_style="grouped", clear_pass_sample_rate=0.0))
    assert result.verdicts["no_threats"].verdict == VerdictValue.UNPROVABLE
    assert result.ungrounded_quotes >= 1


def test_llm_cannot_override_clear_violation(monkeypatch):
    policies = load_policies()
    record = call([turn("agent", "If you don't pay, we will send people to your house.")])
    policy = policies["no_threats"]
    base = funnel._make_verdict(record["call_id"], policy, VerdictValue.VIOLATION, "rule-engine")

    def fake_select_work(*args, **kwargs):
        return [PromptItem(policy, "local", (0,), "uncertain")], {policy.policy_id: base}

    monkeypatch.setattr(funnel, "select_work", fake_select_work)
    client = FakeLLM({policy.policy_id: VerdictValue.PASS})
    result = funnel.run_funnel_sync(record, policies, client, funnel.FunnelConfig(prompt_style="grouped"))
    assert result.verdicts[policy.policy_id].verdict == VerdictValue.VIOLATION
    assert result.blocked_overrides == 1


def test_unauditable_call_skips_llm():
    policies = load_policies()
    record = call(
        [
            turn("agent", "[inaudible] ... [crosstalk]", asr_conf=0.1, no_speech_prob=0.9, compression_ratio=8.0),
        ]
    )
    client = FakeLLM({})
    result = funnel.run_funnel_sync(record, policies, client, funnel.FunnelConfig(prompt_style="grouped"))
    assert result.llm_calls == 0
    assert client.calls == 0
    assert all(v.verdict == VerdictValue.UNINTELLIGIBLE for v in result.verdicts.values())


def test_funnel_merges_metadata_and_llm_verdicts():
    policies = load_policies()
    record = call(
        [
            turn("agent", "Hello, this is Asha, an automated voice assistant from Acme."),
            turn("agent", "People tend to get very uncomfortable when their neighbours start asking questions.", start=4, end=8),
        ],
        metadata={"started_at": "2026-11-10T21:00:00", "lender": "Acme"},
    )
    client = FakeLLM(
        {"no_threats": VerdictValue.VIOLATION},
        evidence={"no_threats": "People tend to get very uncomfortable when their neighbours start asking questions."},
    )
    result = funnel.run_funnel_sync(record, policies, client, funnel.FunnelConfig(prompt_style="grouped", clear_pass_sample_rate=0.0))
    assert result.verdicts["calling_hours"].verdict == VerdictValue.VIOLATION
    assert result.verdicts["calling_hours"].model == "rule-engine"
    assert result.verdicts["no_threats"].verdict == VerdictValue.VIOLATION
    assert result.verdicts["no_threats"].model == "fake-llm"
    assert result.verdicts["no_threats"].evidence is not None
