import json

from synth.inject import (
    InjectionRates,
    dataset_stats,
    generate_calls,
    iter_calls,
    make_plan,
    write_dataset,
)


def test_rates_are_exact_and_reproducible():
    kwargs = dict(
        seed=17,
        violation_rate=0.20,
        noise_rate=0.10,
        gibberish_rate=0.05,
        tamil_rate=0.05,
        prompt_injection_rate=0.05,
        validate=True,
    )
    first = generate_calls(100, **kwargs)
    second = generate_calls(100, **kwargs)
    assert [call["call_id"] for call in first] == [call["call_id"] for call in second]
    stats = dataset_stats(first)
    assert stats["tags"]["violation"] == 20
    assert stats["tags"]["noise"] == 10
    assert stats["tags"]["gibberish"] == 5
    assert stats["tags"]["tamil"] == 5
    assert stats["tags"]["prompt_injection"] == 5


def test_generated_calls_match_the_ingest_schema():
    call = generate_calls(1, seed=3, validate=True)[0]
    assert set(call) == {"call_id", "metadata", "turns", "labels"}
    assert call["metadata"]["language"] in {"en", "hi", "ta"}
    assert call["turns"]
    for turn in call["turns"]:
        assert set(turn) == {
            "speaker",
            "text",
            "start",
            "end",
            "asr_conf",
            "lang",
            "lang_prob",
            "no_speech_prob",
            "compression_ratio",
        }
        assert turn["start"] < turn["end"]
    assert call["labels"]["expected_terminal"] in {
        "AUDITED",
        "PARTIAL",
        "UNAUDITABLE_LOW_CONFIDENCE",
        "UNAUDITABLE_GIBBERISH",
        "UNAUDITABLE_UNSUPPORTED_LANGUAGE",
    }


def test_write_dataset_streams_jsonl(tmp_path):
    path = tmp_path / "calls.jsonl"
    result = write_dataset(path, 25, seed=9, violation_rate=0.2, validate=True)
    assert result["count"] == 25
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 25
    assert json.loads(lines[0])["call_id"] == "c_load_0001"


def test_make_plan_can_be_used_standalone():
    import random

    plan = make_plan(0, random.Random(1), violation_rate=1.0, noise_rate=0.0)
    assert "violation" in plan["tags"]
    assert plan["case"].startswith("synthetic_")
    assert InjectionRates().validate().violation_rate >= 0


def test_iter_calls_does_not_build_a_list(monkeypatch):
    seen = []

    def fake_build_call(base, split, idx, plan):
        seen.append(idx)
        return {"call_id": f"c_{idx}", "metadata": {}, "turns": [], "labels": {"tags": []}}

    import synth.inject as inject

    monkeypatch.setattr(inject.generator, "build_call", fake_build_call)
    records = inject.iter_calls(3, seed=1)
    assert next(records)["call_id"] == "c_1"
    assert seen == [1]
