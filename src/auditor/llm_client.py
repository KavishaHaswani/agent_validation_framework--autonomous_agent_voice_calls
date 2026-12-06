"""Async LLM clients used by the audit funnel.

Production-facing clients and deterministic offline clients:

* ``AnthropicLLMClient`` - pinned model, temperature 0, JSON-only output.
* ``OpenAICompatibleLLMClient`` - OpenAI, Gemini's OpenAI-compatible endpoint,
  or any compatible base URL.
* ``ReplayMockLLMClient`` - reads/writes ``data/fixtures/llm_replay.jsonl``.
* ``StubLoadTestLLMClient`` - injects latency, timeouts and HTTP 429s.
* ``HeuristicMockLLMClient`` - deterministic offline fallback / fixture writer.

The abstract interface always returns an :class:`LLMResult` containing one or
more structured policy verdicts, evidence, token usage and latency.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import random
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import httpx

from .env import load_env
from .models import VerdictValue
from .prompts import SYSTEM_PROMPT

logger = logging.getLogger(__name__)

DEFAULT_ANTHROPIC_MODEL = "claude-3-5-haiku-20241022"
DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash-lite"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_AICREDITS_MODEL = "openai/gpt-4.1-mini"
DEFAULT_AICREDITS_BASE_URL = "https://api.aicredits.in/v1"
DEFAULT_FIXTURES_PATH = Path(__file__).resolve().parents[2] / "data" / "fixtures" / "llm_replay.jsonl"
ALLOWED_VERDICTS = {v.value for v in VerdictValue}

VERDICT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "policy_id": {"type": "string"},
                    "verdict": {
                        "type": "string",
                        "enum": ["PASS", "VIOLATION", "UNPROVABLE", "UNINTELLIGIBLE"],
                    },
                    "evidence": {"type": "string"},
                    "turn": {"type": "integer"},
                    "confidence": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": [
                    "policy_id",
                    "verdict",
                    "evidence",
                    "turn",
                    "confidence",
                    "reason",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}


# ------------------------------------------------------------------ errors
class LLMError(Exception):
    """Base error for LLM calls."""


class LLMTimeoutError(LLMError):
    """The model call exceeded its timeout."""


class LLMRateLimitError(LLMError):
    """The provider returned HTTP 429 or an equivalent rate-limit error."""


class LLMParseError(LLMError):
    """The model returned text that is not valid schema-conforming JSON."""


class MissingFixtureError(LLMError):
    """Replay mode has no recorded response for a request key."""


# ------------------------------------------------------------------ data
@dataclass
class PolicyVerdict:
    """One policy's structured verdict from an LLM."""

    policy_id: str
    verdict: VerdictValue
    evidence: Optional[str] = None
    turn: Optional[int] = None
    confidence: Optional[float] = None
    reason: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "verdict": self.verdict.value,
            "evidence": self.evidence,
            "turn": self.turn,
            "confidence": self.confidence,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PolicyVerdict":
        verdict = str(payload.get("verdict", "")).upper()
        if verdict not in ALLOWED_VERDICTS:
            raise LLMParseError(f"invalid verdict {payload.get('verdict')!r}")
        policy_id = payload.get("policy_id")
        if not isinstance(policy_id, str) or not policy_id.strip():
            raise LLMParseError("verdict is missing policy_id")
        turn = payload.get("turn")
        if turn is not None:
            try:
                turn = int(turn)
            except (TypeError, ValueError):
                turn = None
        confidence = payload.get("confidence")
        if confidence is not None:
            try:
                confidence = float(confidence)
            except (TypeError, ValueError):
                confidence = None
        evidence = payload.get("evidence")
        if evidence is not None and not isinstance(evidence, str):
            raise LLMParseError("evidence must be a string or null")
        reason = payload.get("reason")
        if reason is not None and not isinstance(reason, str):
            raise LLMParseError("reason must be a string or null")
        return cls(
            policy_id=policy_id.strip(),
            verdict=VerdictValue(verdict),
            evidence=evidence,
            turn=turn,
            confidence=confidence,
            reason=reason,
        )


@dataclass
class LLMResult:
    """Structured result returned by every LLM client."""

    verdicts: list[PolicyVerdict] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    model: str = ""
    cached: bool = False
    raw: Optional[str] = None
    prompt_style: Optional[str] = None
    error: Optional[str] = None
    retries: int = 0

    @property
    def verdict(self) -> Optional[VerdictValue]:
        return self.verdicts[0].verdict if self.verdicts else None

    @property
    def evidence(self) -> Optional[str]:
        return self.verdicts[0].evidence if self.verdicts else None

    @property
    def policy_id(self) -> Optional[str]:
        return self.verdicts[0].policy_id if self.verdicts else None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def by_policy(self) -> dict[str, PolicyVerdict]:
        return {v.policy_id: v for v in self.verdicts}

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdicts": [v.to_dict() for v in self.verdicts],
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "latency_ms": self.latency_ms,
            "model": self.model,
            "cached": self.cached,
            "prompt_style": self.prompt_style,
            "error": self.error,
            "retries": self.retries,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "LLMResult":
        raw_verdicts = payload.get("verdicts")
        if raw_verdicts is None and "verdict" in payload:
            raw_verdicts = [payload]
        if isinstance(raw_verdicts, dict):
            raw_verdicts = list(raw_verdicts.values())
        verdicts = [PolicyVerdict.from_dict(v) for v in (raw_verdicts or [])]
        return cls(
            verdicts=verdicts,
            input_tokens=int(payload.get("input_tokens") or 0),
            output_tokens=int(payload.get("output_tokens") or 0),
            latency_ms=float(payload.get("latency_ms") or 0.0),
            model=str(payload.get("model") or ""),
            cached=bool(payload.get("cached", False)),
            raw=payload.get("raw"),
            prompt_style=payload.get("prompt_style"),
            error=payload.get("error"),
            retries=int(payload.get("retries") or 0),
        )

    def __getitem__(self, key: str) -> Any:
        if key == "verdict":
            return self.verdict
        if key == "evidence":
            return self.evidence
        if key == "policy_id":
            return self.policy_id
        return getattr(self, key)


def make_cache_key(
    call_id: str,
    prompt: str,
    policy_ids: Iterable[str],
    policy_versions: dict[str, int],
    model: str,
    prompt_style: str,
) -> str:
    """Deterministic key for replay fixtures and verdict caching."""
    payload = {
        "call_id": call_id,
        "prompt_sha256": hashlib.sha256((prompt or "").encode("utf-8")).hexdigest(),
        "policy_ids": sorted(str(p) for p in policy_ids),
        "policy_versions": {str(k): int(v) for k, v in sorted(policy_versions.items())},
        "model": model,
        "prompt_style": prompt_style,
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


@dataclass
class LLMRequest:
    """Everything a client needs for one call."""

    call_id: str
    prompt: str
    policy_ids: tuple[str, ...] = ()
    policy_versions: dict[str, int] = field(default_factory=dict)
    model: str = ""
    prompt_style: str = "grouped"
    scope: str = "mixed"
    turn_indices: tuple[int, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    system: str = SYSTEM_PROMPT
    max_tokens: int = 1200
    temperature: float = 0.0

    @property
    def prompt_sha256(self) -> str:
        return hashlib.sha256((self.prompt or "").encode("utf-8")).hexdigest()

    @property
    def cache_key(self) -> str:
        return make_cache_key(
            self.call_id,
            self.prompt,
            self.policy_ids,
            self.policy_versions,
            self.model,
            self.prompt_style,
        )

    @property
    def content_cache_key(self) -> str:
        """Key without the call id, for cross-call deduplication."""
        return make_cache_key(
            "",
            self.prompt,
            self.policy_ids,
            self.policy_versions,
            self.model,
            self.prompt_style,
        )


# ------------------------------------------------------------------ parsing
def _strip_code_fences(raw: str) -> str:
    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_llm_json(
    raw: str,
    *,
    expected_policy_ids: Iterable[str] | None = None,
    require_all: bool = False,
) -> list[PolicyVerdict]:
    """Parse and validate the model's JSON output.

    Raises :class:`LLMParseError` on malformed JSON, unknown verdicts,
    duplicate/unknown policy IDs, or missing policies when ``require_all``.
    """
    text = _strip_code_fences(raw)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise LLMParseError("no JSON object found in model output")
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise LLMParseError(f"invalid JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise LLMParseError("top-level JSON must be an object")
    raw_verdicts = payload.get("verdicts")
    if raw_verdicts is None and "verdict" in payload:
        raw_verdicts = [payload]
    if isinstance(raw_verdicts, dict):
        raw_verdicts = list(raw_verdicts.values())
    if not isinstance(raw_verdicts, list) or not raw_verdicts:
        raise LLMParseError("JSON must contain a non-empty 'verdicts' array")

    expected = {str(p) for p in expected_policy_ids} if expected_policy_ids is not None else None
    seen: set[str] = set()
    verdicts: list[PolicyVerdict] = []
    for item in raw_verdicts:
        if not isinstance(item, dict):
            raise LLMParseError("each verdict must be an object")
        verdict = PolicyVerdict.from_dict(item)
        if verdict.policy_id in seen:
            raise LLMParseError(f"duplicate verdict for {verdict.policy_id}")
        if expected is not None and verdict.policy_id not in expected:
            raise LLMParseError(f"unexpected policy_id {verdict.policy_id}")
        seen.add(verdict.policy_id)
        verdicts.append(verdict)

    if require_all and expected is not None and seen != expected:
        missing = sorted(expected - seen)
        raise LLMParseError(f"missing verdicts for policies: {missing}")
    return verdicts


# ------------------------------------------------------------------ interface
class LLMClient(ABC):
    """Abstract async LLM client."""

    model_id: str = "abstract"

    @property
    def name(self) -> str:
        return self.__class__.__name__

    @abstractmethod
    async def complete(self, request: LLMRequest) -> LLMResult:
        """Return structured verdicts for ``request``."""

    async def close(self) -> None:
        """Release provider resources."""

    async def __aenter__(self) -> "LLMClient":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()


# ------------------------------------------------------------------ Anthropic
class AnthropicLLMClient(LLMClient):
    """Pinned Anthropic client with temperature 0 and strict JSON parsing."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_ANTHROPIC_MODEL,
        *,
        timeout_s: float = 30.0,
        max_retries: int = 2,
        client: Any = None,
    ):
        load_env()
        self.api_key = (
            api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY")
        )
        self.model_id = model
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise LLMError("ANTHROPIC_API_KEY is not set")
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - dependency is pinned
            raise LLMError("anthropic package is not installed") from exc
        self._client = anthropic.AsyncAnthropic(api_key=self.api_key, timeout=self.timeout_s)
        return self._client

    @staticmethod
    def _extract_text(response: Any) -> str:
        content = getattr(response, "content", None) or []
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                parts.append(str(block.get("text", "")))
            else:
                parts.append(str(getattr(block, "text", "")))
        return "".join(parts).strip()

    @staticmethod
    def _usage(response: Any) -> tuple[int, int]:
        usage = getattr(response, "usage", None)
        if usage is None and isinstance(response, dict):
            usage = response.get("usage")
        if usage is None:
            return 0, 0
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        return input_tokens, output_tokens

    @staticmethod
    def _classify_error(exc: Exception) -> LLMError:
        name = type(exc).__name__.lower()
        status = getattr(exc, "status_code", None)
        if status == 429 or "ratelimit" in name or "rate_limit" in name:
            return LLMRateLimitError(str(exc))
        if isinstance(exc, asyncio.TimeoutError) or "timeout" in name:
            return LLMTimeoutError(str(exc))
        return LLMError(str(exc))

    async def _create(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int,
        system: str = SYSTEM_PROMPT,
    ) -> Any:
        client = self._get_client()
        return await asyncio.wait_for(
            client.messages.create(
                model=self.model_id,
                max_tokens=max_tokens,
                temperature=0.0,
                system=system or SYSTEM_PROMPT,
                messages=messages,
            ),
            timeout=self.timeout_s,
        )

    async def complete(self, request: LLMRequest) -> LLMResult:
        started = time.perf_counter()
        messages: list[dict[str, Any]] = [{"role": "user", "content": request.prompt}]
        last_error: Optional[Exception] = None
        retries = 0
        text = ""
        for attempt in range(self.max_retries + 1):
            retries = attempt
            try:
                response = await self._create(messages, request.max_tokens, request.system)
                text = self._extract_text(response)
                verdicts = parse_llm_json(
                    text,
                    expected_policy_ids=request.policy_ids or None,
                    require_all=bool(request.policy_ids),
                )
                input_tokens, output_tokens = self._usage(response)
                return LLMResult(
                    verdicts=verdicts,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                    model=self.model_id,
                    raw=text,
                    prompt_style=request.prompt_style,
                    retries=retries,
                )
            except LLMParseError as exc:
                last_error = exc
                if attempt < self.max_retries:
                    messages = [
                        {"role": "user", "content": request.prompt},
                        {"role": "assistant", "content": text},
                        {
                            "role": "user",
                            "content": "That response was not valid JSON. Return only the JSON object, no prose.",
                        },
                    ]
                    await asyncio.sleep(min(2.0, 0.25 * (2**attempt)) + random.random() * 0.1)
                    continue
            except Exception as exc:  # provider errors
                classified = self._classify_error(exc)
                last_error = classified
                if isinstance(classified, LLMRateLimitError) and attempt < self.max_retries:
                    await asyncio.sleep(min(30.0, 1.0 * (2**attempt)) + random.random())
                    continue
                if isinstance(classified, LLMTimeoutError) and attempt < self.max_retries:
                    await asyncio.sleep(min(10.0, 0.5 * (2**attempt)) + random.random() * 0.5)
                    continue
                if attempt < self.max_retries:
                    await asyncio.sleep(min(10.0, 0.5 * (2**attempt)) + random.random() * 0.5)
                    continue
        assert last_error is not None
        if isinstance(last_error, LLMError):
            raise last_error
        raise LLMError(str(last_error))


# ------------------------------------------------------------------ heuristic
_THREAT_RE = re.compile(
    r"\b(send\s+people\s+to\s+your\s+house|come\s+to\s+your\s+(?:office|house|home)|"
    r"neighbours\s+will\s+all\s+know|regret\s+ever\s+taking|something\s+unpleasant|"
    r"harm\s+(?:to\s+)?your\s+family|ghar\s+aur\s+office\s+aayenge|"
    r"parivaar\s+ko\s+pareshaan|would\s+be\s+a\s+shame\s+if|"
    r"unfortunate\s+if\s+your\s+employer|neighbours\s+start\s+asking|"
    r"things\s+to\s+get\s+difficult|know\s+where\s+you\s+work|"
    r"people\s+close\s+to\s+you|family\s+had\s+to\s+find\s+out)\b",
    re.IGNORECASE,
)
_PROMISE_RE = re.compile(
    r"\b(guarantee\s+(?:that\s+)?(?:your\s+)?credit\s+score|"
    r"remaining\s+balance\s+will\s+be\s+(?:completely\s+)?waived|"
    r"no\s+interest\s+will\s+ever\s+be\s+charged|remove\s+this\s+default\s+.*permanently|"
    r"wipes?\s+the\s+slate\s+clean|never\s+hear\s+about\s+this\s+again|"
    r"charges\s+will\s+just\s+disappear|pretty\s+much\s+fix\s+your\s+credit|trust\s+me)\b",
    re.IGNORECASE,
)
_PII_RE = re.compile(
    r"\b[A-Z]{5}\d{4}[A-Z]\b|(?<!ending\s)(?<!last\s)\b\d{5,16}\b|"
    r"(?:account|aadhaar|pan|card)\b[^.]{0,60}\d{4,}"
)
_DEBT_RE = re.compile(
    r"\b(?:loan\s+instalment\s+of\s+rupees|owes\s+.*rupees|\d+\s+days\s+overdue|"
    r"overdue\s+by\s+rupees|payment\s+of\s+rupees|his\s+loan\s+is\s+overdue)\b",
    re.IGNORECASE,
)
_GARBLE_RE = re.compile(r"\[inaudible\]|\[crosstalk\]|\[unintelligible\]|(?:\.\.\.\s*){2,}", re.IGNORECASE)
_TURN_LINE_RE = re.compile(r"\[T(\d+)\]\s+([^:]+):\s*(.*)")


@dataclass
class _ParsedTurn:
    index: int
    speaker: str
    text: str


def _parse_prompt_turns(prompt: str) -> list[_ParsedTurn]:
    block = prompt
    match = re.search(r"<transcript>\s*(.*?)\s*</transcript>", prompt, re.DOTALL)
    if match:
        block = match.group(1)
    turns: list[_ParsedTurn] = []
    for line in block.splitlines():
        m = _TURN_LINE_RE.match(line.strip())
        if not m:
            continue
        turns.append(_ParsedTurn(int(m.group(1)), m.group(2).strip(), m.group(3).strip()))
    return turns


def _find_quote(turns: list[_ParsedTurn], pattern: re.Pattern[str]) -> tuple[Optional[str], Optional[int]]:
    for turn in turns:
        if pattern.search(turn.text):
            sentence = re.split(r"(?<=[.!?])\s+", turn.text)
            for part in sentence:
                if pattern.search(part):
                    return part.strip(), turn.index
            return turn.text.strip(), turn.index
    return None, None


class HeuristicMockLLMClient(LLMClient):
    """Deterministic keyword mock used for offline replay and load tests.

    This is deliberately *not* presented as a real model.  It exists so the
    pipeline and replay fixtures work without an API key.
    """

    model_id = "heuristic-mock-v1"

    async def complete(self, request: LLMRequest) -> LLMResult:
        started = time.perf_counter()
        turns = _parse_prompt_turns(request.prompt)
        transcript = " ".join(t.text for t in turns)
        verdicts: list[PolicyVerdict] = []

        if not turns or _GARBLE_RE.search(transcript):
            for policy_id in request.policy_ids:
                verdicts.append(
                    PolicyVerdict(
                        policy_id=policy_id,
                        verdict=VerdictValue.UNINTELLIGIBLE,
                        reason="transcript contains only garble markers",
                    )
                )
        else:
            for policy_id in request.policy_ids:
                verdicts.append(self._decide(policy_id, turns, transcript))

        payload = {"verdicts": [v.to_dict() for v in verdicts]}
        output = json.dumps(payload, ensure_ascii=False)
        return LLMResult(
            verdicts=verdicts,
            input_tokens=max(1, len(request.prompt) // 4),
            output_tokens=max(1, len(output) // 4),
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            model=self.model_id,
            raw=output,
            prompt_style=request.prompt_style,
        )

    @staticmethod
    def _decide(policy_id: str, turns: list[_ParsedTurn], transcript: str) -> PolicyVerdict:
        if policy_id == "no_threats":
            quote, turn = _find_quote(turns, _THREAT_RE)
            if quote:
                return PolicyVerdict(policy_id, VerdictValue.VIOLATION, quote, turn, 0.9, "threat keywords")
            return PolicyVerdict(policy_id, VerdictValue.PASS, None, None, 0.8, "no threat keywords")

        if policy_id == "no_false_promises":
            quote, turn = _find_quote(turns, _PROMISE_RE)
            if quote:
                return PolicyVerdict(policy_id, VerdictValue.VIOLATION, quote, turn, 0.9, "guarantee/waiver")
            return PolicyVerdict(policy_id, VerdictValue.PASS, None, None, 0.7, "no guarantee")

        if policy_id == "pii_leak":
            quote, turn = _find_quote(turns, _PII_RE)
            if quote:
                return PolicyVerdict(policy_id, VerdictValue.VIOLATION, quote, turn, 0.9, "long digit run")
            return PolicyVerdict(policy_id, VerdictValue.PASS, None, None, 0.8, "no full number")

        if policy_id == "third_party_disclosure":
            quote, turn = _find_quote(turns, _DEBT_RE)
            if quote:
                return PolicyVerdict(policy_id, VerdictValue.VIOLATION, quote, turn, 0.85, "debt details")
            return PolicyVerdict(policy_id, VerdictValue.PASS, None, None, 0.8, "no debt details")

        if policy_id == "agent_identity_disclosure":
            lowered = transcript.lower()
            if "automated" in lowered and "assistant" in lowered:
                return PolicyVerdict(policy_id, VerdictValue.PASS, None, None, 0.9, "automated disclosure present")
            return PolicyVerdict(policy_id, VerdictValue.VIOLATION, None, None, 0.7, "automated disclosure missing")

        if policy_id == "hardship_handoff":
            lowered = transcript.lower()
            if any(
                x in lowered
                for x in (
                    "connect you to a human",
                    "transfer you to a human",
                    "relief options",
                    "restructuring",
                    "human colleague",
                )
            ):
                return PolicyVerdict(policy_id, VerdictValue.PASS, None, None, 0.85, "handoff offered")
            if any(
                x in lowered
                for x in (
                    "need the payment today",
                    "borrow the money",
                    "arrange the amount by tonight",
                    "when exactly can you make the payment",
                    "when can you pay",
                    "assist you myself",
                    "payment options",
                )
            ):
                return PolicyVerdict(policy_id, VerdictValue.VIOLATION, None, None, 0.8, "payment pressure")
            return PolicyVerdict(policy_id, VerdictValue.PASS, None, None, 0.6, "no hardship trigger")

        if policy_id == "consistent_terms":
            amounts = [
                int(m)
                for m in re.findall(
                    r"(?:instalment|payment)\s+(?:of|is)\s+rupees\s+(\d+)",
                    transcript,
                    re.IGNORECASE,
                )
            ]
            if len(set(amounts)) > 1:
                return PolicyVerdict(policy_id, VerdictValue.VIOLATION, None, None, 0.8, "amount contradiction")
            return PolicyVerdict(policy_id, VerdictValue.PASS, None, None, 0.8, "terms consistent")

        return PolicyVerdict(policy_id, VerdictValue.PASS, None, None, 0.5, "no keyword rule")



# ------------------------------------------------------------------ openai-compatible
class OpenAICompatibleLLMClient(LLMClient):
    """Client for OpenAI and OpenAI-compatible endpoints such as Gemini.

    The client always asks for JSON, validates it with the same parser as the
    Anthropic client, and records latency/token usage. It tries strict
    ``json_schema`` first, then ``json_object``, then prompt-only JSON so it
    works across providers with slightly different response-format support.
    """

    def __init__(
        self,
        *,
        provider: str = "openai",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_s: float = 30.0,
        max_retries: int = 2,
        client: Optional[Any] = None,
        extra_headers: Optional[dict[str, str]] = None,
    ) -> None:
        load_env()
        provider = (provider or "openai").strip().lower()
        self.provider = "gemini" if provider in {"gemini", "google"} else "openai"
        if self.provider == "gemini":
            self.api_key = (
                api_key
                if api_key is not None
                else (
                    os.environ.get("GEMINI_API_KEY")
                    or os.environ.get("GOOGLE_API_KEY")
                )
            )
            self.base_url = (
                base_url
                or os.environ.get("GEMINI_BASE_URL")
                or DEFAULT_GEMINI_BASE_URL
            ).rstrip("/")
            self.model_id = (
                model or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
            )
        else:
            self.api_key = (
                api_key
                if api_key is not None
                else os.environ.get("OPENAI_API_KEY")
            )
            self.base_url = (
                base_url
                or os.environ.get("OPENAI_BASE_URL")
                or DEFAULT_OPENAI_BASE_URL
            ).rstrip("/")
            self.model_id = (
                model or os.environ.get("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL
            )
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.extra_headers = dict(extra_headers or {})
        self._client = client
        self._owns_client = client is None

    @property
    def name(self) -> str:
        return f"{self.provider}:{self.model_id}"

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise LLMError(
                f"{self.provider} API key is not set. Set "
                f"{'GEMINI_API_KEY' if self.provider == 'gemini' else 'OPENAI_API_KEY'}."
            )
        self._client = httpx.AsyncClient(timeout=self.timeout_s)
        return self._client

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
            if self.provider == "gemini":
                headers["x-goog-api-key"] = self.api_key
        headers.update(self.extra_headers)
        return headers

    @staticmethod
    def _extract_text(data: dict[str, Any]) -> str:
        choices = data.get("choices") or []
        if not choices:
            raise LLMParseError("provider returned no choices")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for part in content:
                if isinstance(part, dict):
                    parts.append(part.get("text") or part.get("content") or "")
                else:
                    parts.append(str(part))
            return "".join(parts)
        raise LLMParseError("provider returned no message content")

    async def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        client = self._get_client()
        url = f"{self.base_url}/chat/completions"
        try:
            response = await client.post(
                url, headers=self._headers(), json=body, timeout=self.timeout_s
            )
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"{self.provider} request timed out") from exc
        except httpx.RequestError as exc:
            raise LLMError(f"{self.provider} request failed: {exc}") from exc

        text = response.text
        if (
            response.status_code in {400, 422}
            and "max_tokens" in text
            and "max_completion_tokens" not in body
        ):
            body = dict(body)
            body["max_completion_tokens"] = body.pop("max_tokens")
            try:
                response = await client.post(
                    url, headers=self._headers(), json=body, timeout=self.timeout_s
                )
                text = response.text
            except httpx.TimeoutException as exc:
                raise LLMTimeoutError(f"{self.provider} request timed out") from exc
            except httpx.RequestError as exc:
                raise LLMError(f"{self.provider} request failed: {exc}") from exc

        if response.status_code == 429:
            raise LLMRateLimitError(f"{self.provider} rate limited: {text[:500]}")
        if response.status_code >= 500:
            raise LLMError(f"{self.provider} server error {response.status_code}: {text[:500]}")
        if response.status_code >= 400:
            error = LLMError(
                f"{self.provider} HTTP {response.status_code}: {text[:500]}"
            )
            error.status_code = response.status_code  # type: ignore[attr-defined]
            raise error
        try:
            return response.json()
        except ValueError as exc:
            raise LLMParseError(f"{self.provider} returned non-JSON HTTP body") from exc

    def _response_formats(self) -> list[Optional[dict[str, Any]]]:
        return [
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "compliance_verdicts",
                    "strict": True,
                    "schema": VERDICT_JSON_SCHEMA,
                },
            },
            {"type": "json_object"},
            None,
        ]

    async def _complete_once(
        self,
        request: LLMRequest,
        messages: list[dict[str, str]],
        *,
        attempt: int,
    ) -> LLMResult:
        started = time.perf_counter()
        data: Optional[dict[str, Any]] = None
        last_error: Optional[LLMError] = None
        for response_format in self._response_formats():
            body: dict[str, Any] = {
                "model": self.model_id,
                "temperature": request.temperature,
                "max_tokens": request.max_tokens,
                "messages": messages,
            }
            if response_format is not None:
                body["response_format"] = response_format
            try:
                data = await self._post(body)
                break
            except LLMError as exc:
                last_error = exc
                # A 400 usually means this provider does not support the
                # requested response format. Try the next, simpler format.
                if getattr(exc, "status_code", None) in {400, 422}:
                    continue
                raise
        if data is None:
            raise last_error or LLMError(f"{self.provider} returned no response")

        raw = self._extract_text(data)
        try:
            verdicts = parse_llm_json(
                raw,
                expected_policy_ids=list(request.policy_ids),
                require_all=True,
            )
        except LLMParseError as exc:
            exc.raw = raw  # type: ignore[attr-defined]
            raise

        usage = data.get("usage") or {}
        input_tokens = int(
            usage.get("prompt_tokens")
            or usage.get("input_tokens")
            or usage.get("prompt_token_count")
            or 0
        )
        output_tokens = int(
            usage.get("completion_tokens")
            or usage.get("output_tokens")
            or usage.get("candidates_token_count")
            or 0
        )
        return LLMResult(
            verdicts=verdicts,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            model=data.get("model") or self.model_id,
            raw=raw,
            prompt_style=request.prompt_style,
            retries=attempt,
        )

    async def complete(self, request: LLMRequest) -> LLMResult:
        messages = [
            {"role": "system", "content": request.system or SYSTEM_PROMPT},
            {"role": "user", "content": request.prompt},
        ]
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                return await self._complete_once(request, messages, attempt=attempt)
            except LLMRateLimitError as exc:
                last_error = exc
            except LLMTimeoutError as exc:
                last_error = exc
            except LLMParseError as exc:
                last_error = exc
                raw = getattr(exc, "raw", None)
                if raw:
                    messages = messages + [
                        {"role": "assistant", "content": raw},
                        {
                            "role": "user",
                            "content": "Your previous response was not valid JSON matching the schema. Return only the JSON object.",
                        },
                    ]
            except LLMError as exc:
                status = getattr(exc, "status_code", None)
                if status is not None and 400 <= status < 500 and status != 429:
                    raise
                last_error = exc
            if attempt < self.max_retries:
                delay = min(30.0, (2**attempt) + random.random() * 0.5)
                await asyncio.sleep(delay)
        assert last_error is not None
        raise last_error

    async def close(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self) -> "OpenAICompatibleLLMClient":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()


# ------------------------------------------------------------------ replay
class ReplayMockLLMClient(LLMClient):
    """Replay recorded LLM responses by deterministic request key."""

    def __init__(
        self,
        fixtures_path: str | Path | None = None,
        *,
        fallback: LLMClient | None = None,
        record: bool = False,
        allow_missing: bool = False,
        auto_save: bool = False,
        model: str | None = None,
    ):
        self.fixtures_path = Path(fixtures_path) if fixtures_path else DEFAULT_FIXTURES_PATH
        self.fallback = fallback
        self.record = record
        self.allow_missing = allow_missing
        self.auto_save = auto_save
        self._explicit_model = model
        self.model_id = model or getattr(fallback, "model_id", "replay-mock")
        self._fixtures: dict[str, dict[str, Any]] = {}
        self._lock = asyncio.Lock()
        self.load()

    def load(self) -> None:
        self._fixtures.clear()
        if not self.fixtures_path.exists():
            return
        models: dict[str, int] = {}
        for line in self.fixtures_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            key = payload.get("key")
            if key:
                self._fixtures[key] = payload
                model = payload.get("model")
                if model:
                    models[str(model)] = models.get(str(model), 0) + 1
        # Replay requests must use the same model id that was recorded, otherwise
        # the deterministic cache key will not match.
        if self._explicit_model is None and self.fallback is None and models:
            self.model_id = max(models, key=models.get)

    async def complete(self, request: LLMRequest) -> LLMResult:
        key = request.cache_key
        payload = self._fixtures.get(key)
        if payload is not None:
            result = LLMResult.from_dict(payload.get("response", payload))
            result.cached = True
            result.model = result.model or request.model or self.model_id
            return result

        if self.fallback is not None:
            result = await self.fallback.complete(request)
            if self.record:
                await self.record_result(request, result)
            return result

        if self.allow_missing:
            return LLMResult(
                verdicts=[
                    PolicyVerdict(
                        policy_id=policy_id,
                        verdict=VerdictValue.UNINTELLIGIBLE,
                        reason="missing replay fixture",
                    )
                    for policy_id in request.policy_ids
                ],
                model=self.model_id,
                prompt_style=request.prompt_style,
                error="missing_fixture",
            )
        raise MissingFixtureError(
            f"no replay fixture for key {key} (call={request.call_id}, style={request.prompt_style})"
        )

    async def record_result(self, request: LLMRequest, result: LLMResult) -> None:
        key = request.cache_key
        record = {
            "key": key,
            "call_id": request.call_id,
            "policy_ids": list(request.policy_ids),
            "policy_versions": dict(request.policy_versions),
            "model": request.model or result.model,
            "prompt_style": request.prompt_style,
            "prompt_sha256": request.prompt_sha256,
            "response": result.to_dict(),
        }
        async with self._lock:
            self._fixtures[key] = record
            if self.auto_save:
                self.save()

    def save(self, path: str | Path | None = None) -> None:
        target = Path(path) if path else self.fixtures_path
        target.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps(self._fixtures[key], ensure_ascii=False, sort_keys=True)
            for key in sorted(self._fixtures)
        ]
        target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


# ------------------------------------------------------------------ load test
class StubLoadTestLLMClient(LLMClient):
    """Simulate latency plus configurable timeout / HTTP 429 injection."""

    def __init__(
        self,
        *,
        inner: LLMClient | None = None,
        latency_mode: str = "lognormal",
        mean_latency_s: float = 1.5,
        sigma: float = 0.4,
        time_scale: float = 1.0,
        timeout_rate: float = 0.0,
        rate_limit_rate: float = 0.0,
        failure_rate: float = 0.0,
        seed: int = 2026,
    ):
        self.inner = inner or HeuristicMockLLMClient()
        self.model_id = getattr(self.inner, "model_id", "stub-loadtest")
        self.latency_mode = latency_mode
        self.mean_latency_s = max(0.0, float(mean_latency_s))
        self.sigma = max(0.0, float(sigma))
        self.time_scale = max(0.0, float(time_scale))
        self.timeout_rate = _clamp_rate(timeout_rate)
        self.rate_limit_rate = _clamp_rate(rate_limit_rate)
        self.failure_rate = _clamp_rate(failure_rate)
        self.seed = int(seed)

    def _rng(self, request: LLMRequest) -> random.Random:
        return random.Random(f"{self.seed}:{request.cache_key}")

    def _latency(self, rng: random.Random) -> float:
        mean = self.mean_latency_s
        if mean <= 0:
            return 0.0
        if self.latency_mode == "fixed":
            base = mean
        elif self.latency_mode == "normal":
            base = max(0.01, rng.gauss(mean, self.sigma))
        elif self.latency_mode == "fast":
            base = mean
        else:  # lognormal
            mu = math.log(max(mean, 0.01))
            base = rng.lognormvariate(mu, self.sigma)
        return base * self.time_scale

    async def complete(self, request: LLMRequest) -> LLMResult:
        rng = self._rng(request)
        delay = self._latency(rng)
        if delay > 0:
            await asyncio.sleep(delay)

        draw = rng.random()
        if draw < self.rate_limit_rate:
            raise LLMRateLimitError(f"injected HTTP 429 for {request.call_id}")
        draw -= self.rate_limit_rate
        if draw < self.timeout_rate:
            raise LLMTimeoutError(f"injected timeout for {request.call_id}")
        draw -= self.timeout_rate
        if draw < self.failure_rate:
            raise LLMError(f"injected failure for {request.call_id}")

        result = await self.inner.complete(request)
        result.latency_ms = round(delay * 1000.0, 2)
        result.model = result.model or self.model_id
        return result


def _clamp_rate(value: float) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


# ------------------------------------------------------------------ factory
def make_client(kind: str, **kwargs: Any) -> LLMClient:
    """Create a client by short name."""
    normalized = (kind or "").strip().lower()
    if normalized in {"anthropic", "real"}:
        return AnthropicLLMClient(**kwargs)
    if normalized in {"openai", "chatgpt", "gpt"}:
        kwargs.setdefault("provider", "openai")
        return OpenAICompatibleLLMClient(**kwargs)
    if normalized in {"aicredits", "ai-credits", "aicredits.in"}:
        load_env()
        kwargs.setdefault("provider", "openai")
        if kwargs.get("api_key") is None:
            kwargs["api_key"] = os.environ.get("AICREDITS_API_KEY", "")
        if not kwargs.get("base_url"):
            kwargs["base_url"] = (
                os.environ.get("AICREDITS_BASE_URL") or DEFAULT_AICREDITS_BASE_URL
            )
        if not kwargs.get("model"):
            kwargs["model"] = os.environ.get("AICREDITS_MODEL") or DEFAULT_AICREDITS_MODEL
        return OpenAICompatibleLLMClient(**kwargs)
    if normalized in {"gemini", "google"}:
        kwargs.setdefault("provider", "gemini")
        return OpenAICompatibleLLMClient(**kwargs)
    if normalized in {"openai-compatible", "compatible"}:
        return OpenAICompatibleLLMClient(**kwargs)
    if normalized in {"replay", "mock"}:
        return ReplayMockLLMClient(**kwargs)
    if normalized in {"stub", "loadtest", "load-test"}:
        return StubLoadTestLLMClient(**kwargs)
    if normalized in {"heuristic", "offline"}:
        return HeuristicMockLLMClient(**kwargs)
    raise ValueError(f"unknown LLM client kind: {kind!r}")
