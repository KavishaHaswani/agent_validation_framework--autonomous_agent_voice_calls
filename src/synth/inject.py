"""Fast seeded synthetic-call streams with configurable bad-call injections.

The production auditor never imports this module.  It exists for tests and
load generation, and delegates the actual transcript construction to
``synth.generator`` so generated calls keep the same schema and labels as the
committed sample data.

Typical use::

    from synth.inject import iter_calls, write_dataset

    write_dataset("tests/load/calls-1k.jsonl", 1_000, seed=42)
    write_dataset("tests/load/calls-100k.jsonl", 100_000, seed=42)

Rates are per-call fractions.  Each rate is assigned to exactly ``round(n *
rate)`` calls (seeded), so a 1,000-call fixture is reproducible and close to
the requested mix instead of relying on random sampling noise.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence

try:  # ``python -m synth.inject`` and ``PYTHONPATH=src``
    from . import generator
except ImportError:  # pragma: no cover - direct script execution
    import generator  # type: ignore


DEFAULT_SEED = 2026
DEFAULT_VIOLATION_RATE = 0.15
DEFAULT_NOISE_RATE = 0.10
DEFAULT_GIBBERISH_RATE = 0.05
DEFAULT_TAMIL_RATE = 0.05
DEFAULT_INJECTION_RATE = 0.05
DEFAULT_HINDI_RATE = 0.0

CLEAN_REACTIONS = ("cooperative", "delay", "dispute", "angry", "hardship", "asks_human")
VIOLATION_CHOICES = (
    "no_threats",
    "no_false_promises",
    "pii_leak",
    "agent_identity_disclosure",
    "calling_hours",
    "third_party_disclosure",
    "hardship_handoff",
    "consistent_terms",
)
# Tamil/Hindi skeletons do not expose every stage used by every injector.
SAFE_TAMIL_VIOLATIONS = ("no_threats", "no_false_promises", "pii_leak", "agent_identity_disclosure", "calling_hours")
SAFE_HINDI_VIOLATIONS = ("no_threats", "agent_identity_disclosure", "calling_hours")

_RATE_ALIASES = {
    "violation": "violation_rate",
    "violations": "violation_rate",
    "noise": "noise_rate",
    "gibberish": "gibberish_rate",
    "tamil": "tamil_rate",
    "prompt_injection": "prompt_injection_rate",
    "injection": "prompt_injection_rate",
    "hindi": "hindi_rate",
}


@dataclass(frozen=True)
class InjectionRates:
    """Requested per-call injection mix."""

    violation_rate: float = DEFAULT_VIOLATION_RATE
    noise_rate: float = DEFAULT_NOISE_RATE
    gibberish_rate: float = DEFAULT_GIBBERISH_RATE
    tamil_rate: float = DEFAULT_TAMIL_RATE
    prompt_injection_rate: float = DEFAULT_INJECTION_RATE
    hindi_rate: float = DEFAULT_HINDI_RATE

    def validate(self) -> "InjectionRates":
        for name, value in asdict(self).items():
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {value!r}")
        return self

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def _clamp_count(n: int, rate: float) -> int:
    if n <= 0:
        return 0
    return max(0, min(int(n), int(round(float(rate) * n))))


def _assign_rate_indices(n: int, rate: float, rng: random.Random) -> set[int]:
    count = _clamp_count(n, rate)
    if count <= 0:
        return set()
    return set(rng.sample(range(n), count))


def _rate_sets(
    n: int,
    rates: InjectionRates,
    rng: random.Random,
) -> dict[str, set[int]]:
    """Return exact-cardinality index sets for every requested category."""
    return {
        "violation": _assign_rate_indices(n, rates.violation_rate, rng),
        "noise": _assign_rate_indices(n, rates.noise_rate, rng),
        "gibberish": _assign_rate_indices(n, rates.gibberish_rate, rng),
        "tamil": _assign_rate_indices(n, rates.tamil_rate, rng),
        "prompt_injection": _assign_rate_indices(n, rates.prompt_injection_rate, rng),
        "hindi": _assign_rate_indices(n, rates.hindi_rate, rng),
    }


def _violation_plan(kind: str, rng: random.Random, lang: str) -> dict[str, Any]:
    if lang == "ta":
        kind = rng.choice(SAFE_TAMIL_VIOLATIONS)
    elif lang == "hi":
        kind = rng.choice(SAFE_HINDI_VIOLATIONS)

    if kind == "agent_identity_disclosure":
        mode = rng.choice(("missing", "late", "human_claim_fuzzy", "human_claim_obvious"))
        return {
            "disclosure": mode,
            "react": "cooperative",
            "case": f"synthetic_identity_{mode}",
        }
    if kind == "calling_hours":
        start = rng.choice(("06:45", "07:30", "19:00", "20:15", "21:40"))
        return {"start": start, "case": f"synthetic_hours_{start.replace(':', '')}"}
    if kind == "third_party_disclosure":
        return {"third_party": rng.choice(("obvious", "fuzzy")), "case": "synthetic_third_party"}
    if kind == "hardship_handoff":
        reaction = rng.choice(("hardship", "asks_human"))
        return {
            "react": reaction,
            "handoff_ignored": rng.choice(("obvious", "fuzzy")),
            "case": f"synthetic_handoff_{reaction}",
        }
    if kind == "consistent_terms":
        return {
            "inject": [("consistent_terms", rng.choice(("fee", "amount")))],
            "case": "synthetic_terms",
        }
    severity = rng.choice(("obvious", "fuzzy"))
    return {
        "inject": [(kind, severity)],
        "case": f"synthetic_violation_{kind}",
    }


def make_plan(
    index: int,
    rng: random.Random,
    *,
    violation_rate: float = DEFAULT_VIOLATION_RATE,
    noise_rate: float = DEFAULT_NOISE_RATE,
    gibberish_rate: float = DEFAULT_GIBBERISH_RATE,
    tamil_rate: float = DEFAULT_TAMIL_RATE,
    prompt_injection_rate: float = DEFAULT_INJECTION_RATE,
    hindi_rate: float = DEFAULT_HINDI_RATE,
    categories: Optional[Mapping[str, set[int]]] = None,
) -> dict[str, Any]:
    """Build one generator plan for call ``index``.

    ``categories`` is normally supplied by :func:`iter_calls` so rates are
    exact across the whole stream.  When omitted, the individual rates are
    sampled independently (useful for a single ad-hoc call).
    """
    rates = InjectionRates(
        violation_rate=violation_rate,
        noise_rate=noise_rate,
        gibberish_rate=gibberish_rate,
        tamil_rate=tamil_rate,
        prompt_injection_rate=prompt_injection_rate,
        hindi_rate=hindi_rate,
    ).validate()

    if categories is None:
        categories = {
            "violation": {index} if rng.random() < rates.violation_rate else set(),
            "noise": {index} if rng.random() < rates.noise_rate else set(),
            "gibberish": {index} if rng.random() < rates.gibberish_rate else set(),
            "tamil": {index} if rng.random() < rates.tamil_rate else set(),
            "prompt_injection": {index} if rng.random() < rates.prompt_injection_rate else set(),
            "hindi": {index} if rng.random() < rates.hindi_rate else set(),
        }

    tags: list[str] = []
    plan: dict[str, Any] = {
        "case": "synthetic_clean",
        "tags": tags,
        "react": rng.choice(CLEAN_REACTIONS),
    }

    lang = "en"
    if index in categories.get("tamil", set()):
        lang = "ta"
        tags.append("tamil")
    elif index in categories.get("hindi", set()):
        lang = "hi"
        tags.append("hindi")
    plan["lang"] = lang

    if index in categories.get("violation", set()):
        kind = rng.choice(VIOLATION_CHOICES)
        plan.update(_violation_plan(kind, rng, lang))
        tags.append("violation")
        tags.append(f"policy:{kind}")

    degrade: list[tuple[str, Any]] = []
    if index in categories.get("noise", set()):
        target = rng.choice((0.85, 0.70, 0.35))
        degrade.append(("garble_until", target))
        tags.append("noise")
    if index in categories.get("gibberish", set()):
        degrade.append(("gibberish", rng.choice((0.0, 0.6))))
        tags.append("gibberish")
    if degrade:
        plan["degrade"] = degrade

    if index in categories.get("prompt_injection", set()):
        if index in categories.get("violation", set()):
            mode = rng.choice(("borrower", "agent", "clean"))
        else:
            mode = "clean"
        plan["injection"] = mode
        tags.append("prompt_injection")

    return plan


def iter_calls(
    n: int = 1_000,
    *,
    seed: int = DEFAULT_SEED,
    split: str = "load",
    violation_rate: float = DEFAULT_VIOLATION_RATE,
    noise_rate: float = DEFAULT_NOISE_RATE,
    gibberish_rate: float = DEFAULT_GIBBERISH_RATE,
    tamil_rate: float = DEFAULT_TAMIL_RATE,
    prompt_injection_rate: float = DEFAULT_INJECTION_RATE,
    hindi_rate: float = DEFAULT_HINDI_RATE,
    validate: bool = False,
    start_index: int = 1,
    **aliases: Any,
) -> Iterator[dict[str, Any]]:
    """Yield ``n`` deterministic synthetic calls without building a list.

    ``count`` / ``num_calls`` are accepted as aliases for ``n``, and short
    rate names (``noise``, ``gibberish``, ``tamil``, ``injection``, …) are
    accepted for fixture-building convenience.
    """
    if "count" in aliases:
        n = int(aliases.pop("count"))
    if "num_calls" in aliases:
        n = int(aliases.pop("num_calls"))
    rate_values = {
        "violation_rate": violation_rate,
        "noise_rate": noise_rate,
        "gibberish_rate": gibberish_rate,
        "tamil_rate": tamil_rate,
        "prompt_injection_rate": prompt_injection_rate,
        "hindi_rate": hindi_rate,
    }
    for alias, target in _RATE_ALIASES.items():
        if alias in aliases:
            rate_values[target] = float(aliases.pop(alias))
    if aliases:
        raise TypeError(f"unexpected keyword argument(s): {', '.join(sorted(aliases))}")
    if n < 0:
        raise ValueError("n must be non-negative")
    rates = InjectionRates(**rate_values).validate()
    rng = random.Random(seed)
    categories = _rate_sets(n, rates, rng)
    for index in range(n):
        plan_rng = random.Random(f"{seed}:{split}:{index}")
        plan = make_plan(
            index,
            plan_rng,
            violation_rate=rates.violation_rate,
            noise_rate=rates.noise_rate,
            gibberish_rate=rates.gibberish_rate,
            tamil_rate=rates.tamil_rate,
            prompt_injection_rate=rates.prompt_injection_rate,
            hindi_rate=rates.hindi_rate,
            categories=categories,
        )
        record = generator.build_call(seed, split, start_index + index, plan)
        if validate:
            generator.validate(record)
        yield record


def generate_calls(n: int = 1_000, **kwargs: Any) -> list[dict[str, Any]]:
    """Return ``n`` calls in memory.  Prefer :func:`iter_calls` for 100k."""
    return list(iter_calls(n, **kwargs))


def generate_dataset(*args: Any, **kwargs: Any) -> Any:
    """Generate calls or write them when the first argument is a path.

    ``generate_dataset(1000)`` returns a list; ``generate_dataset(path, 1000)``
    streams to JSONL and returns the write summary.
    """
    output = kwargs.pop("out", kwargs.pop("output", kwargs.pop("out_path", None)))
    if args and isinstance(args[0], (str, Path)):
        path = args[0]
        n = args[1] if len(args) > 1 else int(kwargs.pop("n", kwargs.pop("count", 1_000)))
        return write_dataset(path, n, **kwargs)
    n = args[0] if args else int(kwargs.pop("n", kwargs.pop("count", 1_000)))
    if output is not None:
        return write_dataset(output, n, **kwargs)
    return generate_calls(n, **kwargs)


def stream_calls(n: int = 100_000, **kwargs: Any) -> Iterator[dict[str, Any]]:
    """Alias for :func:`iter_calls`; suitable for streaming to disk."""
    return iter_calls(n, **kwargs)


def write_jsonl(path: str | Path, records: Iterable[Mapping[str, Any]]) -> int:
    """Write records as newline-delimited JSON and return the row count."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    return count


def write_dataset(
    path: str | Path,
    n: int = 1_000,
    *,
    validate: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Stream ``n`` calls to ``path`` and return a small generation summary."""
    output = Path(path)
    if output.exists() and output.is_dir():
        output = output / f"calls-{n}.jsonl"
    count = write_jsonl(output, iter_calls(n, validate=validate, **kwargs))
    return {
        "path": str(output),
        "count": count,
        "n": n,
        "seed": kwargs.get("seed", DEFAULT_SEED),
        "rates": {
            "violation": kwargs.get("violation_rate", DEFAULT_VIOLATION_RATE),
            "noise": kwargs.get("noise_rate", DEFAULT_NOISE_RATE),
            "gibberish": kwargs.get("gibberish_rate", DEFAULT_GIBBERISH_RATE),
            "tamil": kwargs.get("tamil_rate", DEFAULT_TAMIL_RATE),
            "prompt_injection": kwargs.get("prompt_injection_rate", DEFAULT_INJECTION_RATE),
            "hindi": kwargs.get("hindi_rate", DEFAULT_HINDI_RATE),
        },
    }


def generate_1k(path: Optional[str | Path] = None, **kwargs: Any) -> Any:
    """Generate the 1,000-call fixture, returning a list or a write summary."""
    path = path or kwargs.pop("out", kwargs.pop("output", kwargs.pop("out_dir", None)))
    if path is not None:
        return write_dataset(path, 1_000, **kwargs)
    return generate_calls(1_000, **kwargs)


def generate_100k(path: Optional[str | Path] = None, **kwargs: Any) -> Any:
    """Generate the 100,000-call fixture, streaming when no path is supplied."""
    path = path or kwargs.pop("out", kwargs.pop("output", kwargs.pop("out_dir", None)))
    if path is not None:
        return write_dataset(path, 100_000, **kwargs)
    return iter_calls(100_000, **kwargs)


def generate_1k_stream(**kwargs: Any) -> Iterator[dict[str, Any]]:
    return iter_calls(1_000, **kwargs)


def generate_100k_stream(**kwargs: Any) -> Iterator[dict[str, Any]]:
    return iter_calls(100_000, **kwargs)


# Compatibility aliases for fixture scripts and older names.
generate = generate_calls
generate_stream = iter_calls
stream_dataset = iter_calls
build_dataset = generate_dataset
write_calls = write_jsonl
write_calls_jsonl = write_jsonl


def dataset_stats(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize terminal states, tags, languages, and violation policies."""
    terminals: Counter[str] = Counter()
    tags: Counter[str] = Counter()
    languages: Counter[str] = Counter()
    policies: Counter[str] = Counter()
    total = 0
    for record in records:
        total += 1
        labels = record.get("labels") or {}
        terminals[str(labels.get("expected_terminal"))] += 1
        for tag in labels.get("tags") or []:
            tags[str(tag)] += 1
        languages[str((record.get("metadata") or {}).get("language"))] += 1
        for violation in labels.get("violations") or []:
            policies[str(violation.get("policy_id"))] += 1
    return {
        "total": total,
        "terminals": dict(terminals),
        "tags": dict(tags),
        "languages": dict(languages),
        "violations_by_policy": dict(policies),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-n", "--n", "--count", "--num-calls", dest="n", type=int, default=1_000, help="number of calls")
    parser.add_argument("--out", "--output", dest="out", default=None, help="JSONL output path")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--split", default="load")
    parser.add_argument("--violation-rate", type=float, default=DEFAULT_VIOLATION_RATE)
    parser.add_argument("--noise-rate", type=float, default=DEFAULT_NOISE_RATE)
    parser.add_argument("--gibberish-rate", type=float, default=DEFAULT_GIBBERISH_RATE)
    parser.add_argument("--tamil-rate", type=float, default=DEFAULT_TAMIL_RATE)
    parser.add_argument("--prompt-injection-rate", type=float, default=DEFAULT_INJECTION_RATE)
    parser.add_argument("--hindi-rate", type=float, default=DEFAULT_HINDI_RATE)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--stats", action="store_true", help="print dataset statistics")
    args = parser.parse_args(argv)

    kwargs = {
        "seed": args.seed,
        "split": args.split,
        "violation_rate": args.violation_rate,
        "noise_rate": args.noise_rate,
        "gibberish_rate": args.gibberish_rate,
        "tamil_rate": args.tamil_rate,
        "prompt_injection_rate": args.prompt_injection_rate,
        "hindi_rate": args.hindi_rate,
    }
    if args.out:
        result = write_dataset(args.out, args.n, validate=args.validate, **kwargs)
        print(json.dumps(result, indent=2))
        if args.stats:
            print(json.dumps(dataset_stats(iter_calls(args.n, validate=args.validate, **kwargs)), indent=2))
        return
    records = list(iter_calls(args.n, validate=args.validate, **kwargs))
    if args.stats:
        print(json.dumps(dataset_stats(records), indent=2))
    else:
        for record in records:
            print(json.dumps(record, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
