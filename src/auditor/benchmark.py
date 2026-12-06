"""Prompt-style comparison and benchmark harness.

Run with the deterministic heuristic client for an offline comparison, or with
``--client anthropic`` when ``ANTHROPIC_API_KEY`` is available to capture real
pinned-model accuracy and cost.  The harness also records replay fixtures.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from .asr_signals import analyze_call, UNAUDITABLE
from .cache import CachingLLMClient, LLMCache
from .env import load_env
from .funnel import FunnelConfig, run_funnel
from .llm_client import (
    AnthropicLLMClient,
    DEFAULT_AICREDITS_BASE_URL,
    DEFAULT_AICREDITS_MODEL,
    DEFAULT_ANTHROPIC_MODEL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_OPENAI_MODEL,
    HeuristicMockLLMClient,
    LLMClient,
    OpenAICompatibleLLMClient,
    ReplayMockLLMClient,
    make_client,
)
from .models import Policy, VerdictValue
from .prompts import PromptStyle
from .rules import load_policies

DEFAULT_BENCHMARK = Path(__file__).resolve().parents[2] / "data" / "sample" / "test.jsonl"
DEFAULT_SAMPLE_DIR = Path(__file__).resolve().parents[2] / "data" / "sample"
DEFAULT_FIXTURES = Path(__file__).resolve().parents[2] / "data" / "fixtures" / "llm_replay.jsonl"
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "data" / "results" / "benchmark.json"

# Illustrative list prices per 1M tokens.  Adjust to the provider's current
# contract before using these numbers for budgeting.
PRICING_BY_MODEL: dict[str, dict[str, float]] = {
    "claude-3-5-haiku-20241022": {"input_per_1m": 0.80, "output_per_1m": 4.00},
    "gpt-4.1-nano": {"input_per_1m": 0.10, "output_per_1m": 0.40},
    "gpt-4.1-mini": {"input_per_1m": 0.40, "output_per_1m": 1.60},
    "gpt-4o-mini": {"input_per_1m": 0.15, "output_per_1m": 0.60},
    "gemini-2.5-flash-lite": {"input_per_1m": 0.10, "output_per_1m": 0.40},
    "gemini-2.5-flash": {"input_per_1m": 0.30, "output_per_1m": 2.50},
}
DEFAULT_PRICING: dict[str, float] = PRICING_BY_MODEL["claude-3-5-haiku-20241022"]


def pricing_for(model: str) -> dict[str, float]:
    return PRICING_BY_MODEL.get(model, DEFAULT_PRICING)


@dataclass
class BinaryMetrics:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 1.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return (2 * p * r / (p + r)) if (p + r) else 0.0

    def add(self, truth_violation: bool, pred_violation: bool) -> None:
        if truth_violation and pred_violation:
            self.tp += 1
        elif pred_violation and not truth_violation:
            self.fp += 1
        elif truth_violation and not pred_violation:
            self.fn += 1
        else:
            self.tn += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
        }


@dataclass
class StyleMetrics:
    style: str
    calls: int = 0
    exact_matches: int = 0
    exact_total: int = 0
    binary: BinaryMetrics = field(default_factory=BinaryMetrics)
    per_policy: dict[str, BinaryMetrics] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    latency_ms: float = 0.0
    errors: int = 0
    ungrounded_quotes: int = 0
    blocked_overrides: int = 0
    sampled_clear_passes: int = 0
    sample_misses: int = 0
    first_error: Optional[str] = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def tokens_per_call(self) -> float:
        return self.total_tokens / self.calls if self.calls else 0.0

    @property
    def llm_calls_per_call(self) -> float:
        return self.llm_calls / self.calls if self.calls else 0.0

    @property
    def avg_latency_ms(self) -> float:
        return self.latency_ms / self.llm_calls if self.llm_calls else 0.0

    @property
    def exact_accuracy(self) -> float:
        return self.exact_matches / self.exact_total if self.exact_total else 0.0

    def cost_per_1k_calls(self, pricing: dict[str, float]) -> float:
        if not self.calls:
            return 0.0
        input_per_call = self.input_tokens / self.calls
        output_per_call = self.output_tokens / self.calls
        return 1000.0 * (
            input_per_call / 1_000_000.0 * pricing["input_per_1m"]
            + output_per_call / 1_000_000.0 * pricing["output_per_1m"]
        )

    def to_dict(self, pricing: dict[str, float]) -> dict[str, Any]:
        return {
            "style": self.style,
            "calls": self.calls,
            "precision": round(self.binary.precision, 4),
            "recall": round(self.binary.recall, 4),
            "f1": round(self.binary.f1, 4),
            "exact_accuracy": round(self.exact_accuracy, 4),
            "tp": self.binary.tp,
            "fp": self.binary.fp,
            "fn": self.binary.fn,
            "tn": self.binary.tn,
            "per_policy": {pid: m.to_dict() for pid, m in sorted(self.per_policy.items())},
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "tokens_per_call": round(self.tokens_per_call, 2),
            "cost_per_1k_calls": round(self.cost_per_1k_calls(pricing), 4),
            "llm_calls": self.llm_calls,
            "llm_calls_per_call": round(self.llm_calls_per_call, 3),
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "errors": self.errors,
            "first_error": self.first_error,
            "ungrounded_quotes": self.ungrounded_quotes,
            "blocked_overrides": self.blocked_overrides,
            "sampled_clear_passes": self.sampled_clear_passes,
            "sample_miss_rate": round(self.sample_misses / self.sampled_clear_passes, 4)
            if self.sampled_clear_passes
            else None,
        }


def load_calls(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _policy_map(policies: dict[str, Policy] | Iterable[Policy]) -> dict[str, Policy]:
    if isinstance(policies, dict):
        return policies
    return {p.policy_id: p for p in policies}


def ground_truth(record: dict[str, Any], policies: dict[str, Policy]) -> Optional[dict[str, VerdictValue]]:
    """Return per-policy ground truth, or None when the call is unauditable."""
    policies = _policy_map(policies)
    label = record.get("labels", {})
    if str(label.get("expected_terminal", "")).startswith("UNAUDITABLE_"):
        return None
    truth = {pid: VerdictValue.PASS for pid in policies.keys()}
    for violation in label.get("violations", []):
        truth[violation["policy_id"]] = VerdictValue.VIOLATION
    for policy_id in label.get("unprovable", []):
        truth[policy_id] = VerdictValue.UNPROVABLE
    return truth


async def evaluate_style(
    calls: Iterable[dict[str, Any]],
    policies: dict[str, Policy],
    style: str,
    client: LLMClient,
    *,
    sample_rate: float = 0.05,
    apply_sampled_llm: bool = False,
) -> StyleMetrics:
    policies = _policy_map(policies)
    metrics = StyleMetrics(style=style)
    config = FunnelConfig(
        prompt_style=style,
        clear_pass_sample_rate=sample_rate,
        apply_sampled_llm=apply_sampled_llm,
    )
    for record in calls:
        truth = ground_truth(record, policies)
        if truth is None:
            continue
        asr = analyze_call(record)
        if asr.classification == UNAUDITABLE:
            continue
        result = await run_funnel(record, policies, client, config, asr_report=asr)
        metrics.calls += 1
        metrics.input_tokens += result.input_tokens
        metrics.output_tokens += result.output_tokens
        metrics.llm_calls += result.llm_calls
        metrics.latency_ms += result.latency_ms
        metrics.errors += len(result.errors)
        if result.errors and metrics.first_error is None:
            metrics.first_error = result.errors[0]
        metrics.ungrounded_quotes += result.ungrounded_quotes
        metrics.blocked_overrides += result.blocked_overrides
        metrics.sampled_clear_passes += len(result.sampled_clear_passes)
        metrics.sample_misses += sum(
            1 for sample in result.samples
            if sample.get("llm_verdict") == VerdictValue.VIOLATION.value
        )

        for policy_id, expected in truth.items():
            actual = result.verdicts.get(policy_id)
            actual_value = actual.verdict if actual else VerdictValue.UNPROVABLE
            metrics.exact_total += 1
            if actual_value == expected:
                metrics.exact_matches += 1
            metrics.binary.add(
                truth_violation=(expected == VerdictValue.VIOLATION),
                pred_violation=(actual_value == VerdictValue.VIOLATION),
            )
            metrics.per_policy.setdefault(policy_id, BinaryMetrics()).add(
                truth_violation=(expected == VerdictValue.VIOLATION),
                pred_violation=(actual_value == VerdictValue.VIOLATION),
            )
    return metrics


async def run_comparison(
    calls: list[dict[str, Any]],
    policies: dict[str, Policy],
    styles: Iterable[str],
    client_factory: Callable[[str], LLMClient],
    *,
    sample_rate: float = 0.05,
    apply_sampled_llm: bool = False,
) -> dict[str, StyleMetrics]:
    results: dict[str, StyleMetrics] = {}
    for style in styles:
        client = client_factory(style)
        results[style] = await evaluate_style(
            calls,
            policies,
            style,
            client,
            sample_rate=sample_rate,
            apply_sampled_llm=apply_sampled_llm,
        )
    return results


async def record_fixtures_for_calls(
    calls: Iterable[dict[str, Any]],
    policies: dict[str, Policy],
    styles: Iterable[str],
    base_client: LLMClient,
    fixtures_path: str | Path,
    *,
    sample_rate: float = 0.05,
) -> int:
    """Run the funnel and append every request/response to the replay file."""
    policies = _policy_map(policies)
    recorder = ReplayMockLLMClient(
        fixtures_path,
        fallback=base_client,
        record=True,
        auto_save=False,
    )
    for style in styles:
        config = FunnelConfig(prompt_style=style, clear_pass_sample_rate=sample_rate)
        for record in calls:
            asr = analyze_call(record)
            if asr.classification == UNAUDITABLE:
                continue
            await run_funnel(record, policies, recorder, config, asr_report=asr)
    recorder.save()
    return len(recorder._fixtures)


def select_winner(results: dict[str, StyleMetrics], pricing: dict[str, float]) -> str:
    """Highest F1, then lowest cost, then lowest token count."""
    return min(
        results,
        key=lambda style: (
            -round(results[style].binary.f1, 6),
            results[style].cost_per_1k_calls(pricing),
            results[style].total_tokens,
        ),
    )


def _print_table(results: dict[str, StyleMetrics], pricing: dict[str, float]) -> None:
    header = (
        f"{'style':<12} {'prec':>6} {'rec':>6} {'f1':>6} {'exact':>6} "
        f"{'tok/call':>9} {'$/1k':>8} {'calls/call':>10} {'lat(ms)':>8} {'err':>4}"
    )
    print(header)
    print("-" * len(header))
    for style, metrics in results.items():
        print(
            f"{style:<12} {metrics.binary.precision:>6.3f} {metrics.binary.recall:>6.3f} "
            f"{metrics.binary.f1:>6.3f} {metrics.exact_accuracy:>6.3f} "
            f"{metrics.tokens_per_call:>9.1f} {metrics.cost_per_1k_calls(pricing):>8.4f} "
            f"{metrics.llm_calls_per_call:>10.2f} {metrics.avg_latency_ms:>8.1f} {metrics.errors:>4d}"
        )


def _fallback_or_exit(args: argparse.Namespace, provider: str, env_var: str) -> tuple[LLMClient, str]:
    if not args.allow_mock_fallback:
        raise SystemExit(
            f"{env_var} is not set. Re-run with --allow-mock-fallback "
            "to use the deterministic heuristic client, or set the key for a real run."
        )
    print(
        f"WARNING: {env_var} is not set; using the heuristic mock. "
        "These numbers are NOT real-model metrics.",
        file=sys.stderr,
    )
    return HeuristicMockLLMClient(), f"heuristic-mock-v1 ({provider} fallback)"


def _build_client(args: argparse.Namespace) -> tuple[LLMClient, str]:
    load_env()
    kind = args.client.lower()
    model = args.model.strip() if args.model else ""
    if kind in {"auto", ""}:
        if os.environ.get("AICREDITS_API_KEY"):
            kind = "aicredits"
        elif os.environ.get("OPENAI_API_KEY"):
            kind = "openai"
        elif os.environ.get("ANTHROPIC_API_KEY"):
            kind = "anthropic"
        elif os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
            kind = "gemini"
        else:
            kind = "openai"
    if kind in {"anthropic", "real"}:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            return _fallback_or_exit(args, "anthropic", "ANTHROPIC_API_KEY")
        resolved = model or os.environ.get("ANTHROPIC_MODEL") or DEFAULT_ANTHROPIC_MODEL
        return AnthropicLLMClient(model=resolved), resolved
    if kind in {"openai", "chatgpt", "gpt"}:
        if not os.environ.get("OPENAI_API_KEY"):
            return _fallback_or_exit(args, "openai", "OPENAI_API_KEY")
        resolved = model or os.environ.get("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL
        return OpenAICompatibleLLMClient(
            provider="openai", model=resolved, base_url=args.base_url or None
        ), resolved
    if kind in {"aicredits", "ai-credits", "aicredits.in"}:
        api_key = os.environ.get("AICREDITS_API_KEY")
        if not api_key:
            return _fallback_or_exit(args, "aicredits", "AICREDITS_API_KEY")
        resolved = model or os.environ.get("AICREDITS_MODEL") or DEFAULT_AICREDITS_MODEL
        return OpenAICompatibleLLMClient(
            provider="openai",
            api_key=api_key,
            model=resolved,
            base_url=(
                args.base_url
                or os.environ.get("AICREDITS_BASE_URL")
                or DEFAULT_AICREDITS_BASE_URL
            ),
        ), resolved
    if kind in {"gemini", "google"}:
        if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
            return _fallback_or_exit(args, "gemini", "GEMINI_API_KEY")
        resolved = model or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        return OpenAICompatibleLLMClient(
            provider="gemini", model=resolved, base_url=args.base_url or None
        ), resolved
    if kind in {"openai-compatible", "compatible"}:
        if not os.environ.get("OPENAI_API_KEY"):
            return _fallback_or_exit(args, "openai-compatible", "OPENAI_API_KEY")
        resolved = model or os.environ.get("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL
        return OpenAICompatibleLLMClient(
            provider="openai",
            model=resolved,
            base_url=args.base_url or None,
        ), resolved
    if kind in {"replay", "mock"}:
        replay_model = model or None
        return (
            ReplayMockLLMClient(args.fixtures, allow_missing=True, model=replay_model),
            replay_model or "replay",
        )
    if kind in {"stub", "loadtest", "load-test"}:
        return make_client(
            "stub",
            latency_mode=args.latency_mode,
            time_scale=args.time_scale,
            timeout_rate=args.timeout_rate,
            rate_limit_rate=args.rate_limit_rate,
        ), "stub"
    return HeuristicMockLLMClient(), "heuristic-mock-v1"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calls", default=str(DEFAULT_BENCHMARK))
    parser.add_argument("--styles", default="per_policy,grouped,all_in_one")
    parser.add_argument(
        "--client",
        default="auto",
        help="auto | openai | anthropic | gemini | aicredits | openai-compatible | heuristic | replay | stub",
    )
    parser.add_argument("--model", default="")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--pricing-input", type=float, default=0.0)
    parser.add_argument("--pricing-output", type=float, default=0.0)
    parser.add_argument("--cache-db", default="")
    parser.add_argument("--cache-key-mode", choices=("call", "content"), default="call")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--sample-rate", type=float, default=0.05)
    parser.add_argument("--apply-sampled-llm", action="store_true")
    parser.add_argument("--fixtures", default=str(DEFAULT_FIXTURES))
    parser.add_argument("--record-fixtures", action="store_true")
    parser.add_argument("--allow-mock-fallback", action="store_true")
    parser.add_argument("--latency-mode", default="fast")
    parser.add_argument("--time-scale", type=float, default=0.001)
    parser.add_argument("--timeout-rate", type=float, default=0.0)
    parser.add_argument("--rate-limit-rate", type=float, default=0.0)
    args = parser.parse_args()
    load_env()

    loaded_policies = load_policies()
    policies = (
        loaded_policies
        if isinstance(loaded_policies, dict)
        else {p.policy_id: p for p in loaded_policies}
    )
    calls = load_calls(args.calls)
    if args.limit:
        calls = calls[: args.limit]
    styles = [style.strip() for style in args.styles.split(",") if style.strip()]

    base_client, model_label = _build_client(args)
    pricing = pricing_for(getattr(base_client, "model_id", model_label))
    if args.pricing_input or args.pricing_output:
        pricing = {
            "input_per_1m": args.pricing_input or pricing["input_per_1m"],
            "output_per_1m": args.pricing_output or pricing["output_per_1m"],
        }
    cache: LLMCache | None = None
    client: LLMClient = base_client
    if args.cache_db:
        cache = LLMCache(args.cache_db, key_mode=args.cache_key_mode)
        client = CachingLLMClient(base_client, cache)

    def factory(style: str) -> LLMClient:
        return client

    sample_calls = None
    if args.record_fixtures:
        sample_calls = load_calls(DEFAULT_SAMPLE_DIR / "dev.jsonl") + load_calls(
            DEFAULT_SAMPLE_DIR / "test.jsonl"
        )
        if args.limit:
            sample_calls = sample_calls[: args.limit]

    async def _run_async() -> tuple[dict[str, Any], Optional[int]]:
        try:
            results = await run_comparison(
                calls,
                policies,
                styles,
                factory,
                sample_rate=args.sample_rate,
                apply_sampled_llm=args.apply_sampled_llm,
            )
            recorded = None
            if sample_calls is not None:
                recorded = await record_fixtures_for_calls(
                    sample_calls,
                    policies,
                    styles,
                    client,
                    args.fixtures,
                    sample_rate=args.sample_rate,
                )
            return results, recorded
        finally:
            close = getattr(client, "close", None)
            if close is not None:
                await close()

    results, recorded_count = asyncio.run(_run_async())
    winner = select_winner(results, pricing)
    _print_table(results, pricing)
    print(f"\nwinning style: {winner}")
    if any(metrics.first_error for metrics in results.values()):
        print("\nerrors:")
        for style, metrics in results.items():
            if metrics.first_error:
                print(f"  {style}: {metrics.first_error}")
    if cache is not None:
        print(json.dumps(cache.stats(), indent=2))

    payload = {
        "client": model_label,
        "model": getattr(base_client, "model_id", model_label),
        "pricing": pricing,
        "calls": len(calls),
        "winner": winner,
        "cache_stats": cache.stats() if cache is not None else None,
        "styles": {style: metrics.to_dict(pricing) for style, metrics in results.items()},
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")

    if args.record_fixtures:
        print(f"recorded {recorded_count} replay fixtures in {args.fixtures}")
        if model_label.startswith("heuristic"):
            print(
                "NOTE: fixtures were recorded from the deterministic heuristic mock, "
                "not from a real model.",
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()
