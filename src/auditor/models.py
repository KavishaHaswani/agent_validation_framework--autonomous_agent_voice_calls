"""Core domain enums and Pydantic models for the post-call compliance auditor."""
from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class LedgerState(str, Enum):
    """Lifecycle states of a call in the ingestion and audit ledger."""

    RECEIVED = "RECEIVED"
    TRANSCRIBED = "TRANSCRIBED"
    AUDITED = "AUDITED"
    PARTIAL = "PARTIAL"
    UNAUDITABLE = "UNAUDITABLE"
    FAILED = "FAILED"

    @property
    def is_terminal(self) -> bool:
        """Return True for accounted-for end states."""
        return self in (
            LedgerState.AUDITED,
            LedgerState.PARTIAL,
            LedgerState.UNAUDITABLE,
            LedgerState.FAILED,
        )


class VerdictValue(str, Enum):
    """Possible outcomes stored for a (call_id, policy_id, policy_version) verdict."""

    PASS = "PASS"
    VIOLATION = "VIOLATION"
    UNPROVABLE = "UNPROVABLE"
    UNINTELLIGIBLE = "UNINTELLIGIBLE"


class RuleDecision(str, Enum):
    """Layer-1 deterministic triage result before optional LLM escalation."""

    CLEAR_PASS = "CLEAR_PASS"
    CLEAR_VIOLATION = "CLEAR_VIOLATION"
    UNCERTAIN = "UNCERTAIN"
    UNPROVABLE = "UNPROVABLE"


class PolicyType(str, Enum):
    """Evaluation scope of a policy."""

    LOCAL = "local"
    CALL = "call"
    METADATA = "metadata"


class ReviewReason(str, Enum):
    """Reasons a call is routed into the human review queue."""

    VIOLATION = "VIOLATION"
    PARTIAL = "PARTIAL"
    UNAUDITABLE_LOW_CONFIDENCE = "UNAUDITABLE_LOW_CONFIDENCE"
    UNAUDITABLE_GIBBERISH = "UNAUDITABLE_GIBBERISH"
    UNAUDITABLE_UNSUPPORTED_LANGUAGE = "UNAUDITABLE_UNSUPPORTED_LANGUAGE"
    UNPROVABLE_DISCLOSURE = "UNPROVABLE_DISCLOSURE"
    LOW_COVERAGE = "LOW_COVERAGE"
    DLQ_AGED = "DLQ_AGED"


class ReviewDecision(str, Enum):
    """Human reviewer adjudication options."""

    CONFIRM_VIOLATION = "CONFIRM_VIOLATION"
    FALSE_POSITIVE = "FALSE_POSITIVE"
    ESCALATE = "ESCALATE"


class DLQStatus(str, Enum):
    """Status of a call inside the dead-letter queue."""

    PENDING = "PENDING"
    AGED_REVIEW = "AGED_REVIEW"
    RECOVERED = "RECOVERED"


class Turn(BaseModel):
    """Single diarized transcript turn with timestamps and ASR quality signals."""

    model_config = ConfigDict(extra="ignore")

    speaker: str
    text: str
    start: float
    end: float
    asr_conf: Optional[float] = None
    lang: Optional[str] = None
    lang_prob: Optional[float] = None
    no_speech_prob: Optional[float] = None
    compression_ratio: Optional[float] = None

    @property
    def duration(self) -> float:
        """Duration of the turn in seconds."""
        return max(0.0, self.end - self.start)


class CallMetadata(BaseModel):
    """Metadata delivered alongside a call transcript or CSV call log."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    campaign_id: Optional[str] = None
    bot_version: Optional[str] = None
    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    duration_s: Optional[float] = None
    language: Optional[str] = None
    due_date: Optional[str] = None
    days_past_due: Optional[int] = None
    disposition: Optional[str] = Field(default=None, alias="telephony_disposition")
    lender: Optional[str] = None
    recording_url: Optional[str] = None
    agent_id: Optional[str] = None
    org_id: Optional[str] = None
    installment_id: Optional[str] = None


class CallRecord(BaseModel):
    """Normalized call input containing metadata and ordered transcript turns."""

    model_config = ConfigDict(extra="ignore")

    call_id: str
    metadata: CallMetadata = Field(default_factory=CallMetadata)
    turns: list[Turn] = Field(default_factory=list)
    source: str = "synthetic"


class Policy(BaseModel):
    """Versioned compliance policy loaded from config/policies.yaml or SQLite."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    policy_id: str = Field(alias="id")
    version: int
    type: PolicyType
    text: str
    active_from: str
    params: dict[str, Any] = Field(default_factory=dict)
    rules: dict[str, Any] = Field(default_factory=dict)

    @field_validator("active_from", mode="before")
    @classmethod
    def _coerce_active_from(cls, v: Any) -> str:
        if isinstance(v, (date, datetime)):
            return v.isoformat()
        return str(v)


class VerdictResult(BaseModel):
    """Audited verdict for one (call, policy, version) tuple."""

    model_config = ConfigDict(extra="ignore")

    call_id: str
    policy_id: str
    policy_version: int
    model: str
    verdict: VerdictValue
    evidence: Optional[str] = None
    evidence_turn: Optional[int] = None
    evidence_start: Optional[float] = None
    evidence_end: Optional[float] = None
    rule_decision: Optional[RuleDecision] = None
    latency_ms: Optional[float] = None
    created_at: Optional[str] = None


class ReauditPlan(BaseModel):
    """Dry-run or execution plan for re-auditing calls after policy updates."""

    model_config = ConfigDict(extra="ignore")

    requested_policies: list[str]
    affected_policies: list[str]
    policy_versions: dict[str, int]
    include_dependents: bool = True
    since: Optional[str] = None
    until: Optional[str] = None
    affected_calls: int = 0
    affected_pairs: int = 0
    estimated_llm_calls: int = 0
    call_ids: list[str] = Field(default_factory=list)


class DLQItem(BaseModel):
    """Dead-letter queue record tracking transient failure retries and aging."""

    model_config = ConfigDict(extra="ignore")

    call_id: str
    attempt_count: int = 0
    replay_count: int = 0
    first_failed_at: str
    last_failed_at: str
    last_error: Optional[str] = None
    next_retry_at: Optional[str] = None
    status: DLQStatus = DLQStatus.PENDING
