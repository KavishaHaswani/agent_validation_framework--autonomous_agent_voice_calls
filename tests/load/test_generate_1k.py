from synth.inject import dataset_stats, generate_calls


def test_one_thousand_call_fixture_has_requested_mix():
    calls = generate_calls(1_000, seed=42)
    stats = dataset_stats(calls)
    assert stats["total"] == 1_000
    assert stats["tags"]["violation"] == 150
    assert stats["tags"]["noise"] == 100
    assert stats["tags"]["gibberish"] == 50
    assert stats["tags"]["tamil"] == 50
    assert stats["tags"]["prompt_injection"] == 50
    assert sum(stats["terminals"].values()) == 1_000
