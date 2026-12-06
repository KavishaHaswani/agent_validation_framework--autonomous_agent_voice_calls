"""Generate a held-out synthetic benchmark set for prompt-style comparison.

The benchmark uses ``src/synth/generator.py`` with fresh seeds and the
``bench`` split.  It never reads ``data/sample/test.jsonl``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .generator import build_call, plans, validate


def generate_benchmark(
    out_path: str | Path,
    *,
    n_calls: int = 180,
    base_seed: int = 3100,
    split: str = "bench",
) -> list[dict[str, Any]]:
    """Generate ``n_calls`` labelled calls and write them as JSONL."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plan_list = plans()
    records: list[dict[str, Any]] = []
    seed_offset = 0
    while len(records) < n_calls:
        seed = base_seed + seed_offset
        for index, plan in enumerate(plan_list, start=1):
            if len(records) >= n_calls:
                break
            record = build_call(seed, split, index, plan)
            record["call_id"] = f"c_{split}_{seed}_{index:04d}"
            validate(record)
            records.append(record)
        seed_offset += 1

    out_path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/benchmark/bench.jsonl")
    parser.add_argument("--n", type=int, default=180)
    parser.add_argument("--seed", type=int, default=3100)
    args = parser.parse_args()
    records = generate_benchmark(args.out, n_calls=args.n, base_seed=args.seed)
    from collections import Counter

    terminals = Counter(record["labels"]["expected_terminal"] for record in records)
    print(f"wrote {len(records)} calls to {args.out}")
    print("terminal:", dict(terminals))


if __name__ == "__main__":
    main()
