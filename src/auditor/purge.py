"""Retention-aware transcript and verdict purging.

Only transcript rows and verdict rows are deleted. Calls and ledger rows stay
in place so the audit trail remains reconcilable. Transcript deletes are
allowed by the append-only trigger; transcript updates are not.
"""
from __future__ import annotations

import logging
import sqlite3
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional

import yaml

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RETENTION_PATH = _ROOT / "config" / "retention.yaml"
_DEFAULT_VALUES = {
    "transcripts_days": 90,
    "verdicts_days": 365,
    "flagged_calls_days": 730,
    "hold_while_review_open": True,
    "hold_dlq_unresolved": True,
}


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in {"", "0", "false", "no", "off"}
    return bool(value)


def _normalize_config(config: Optional[dict[str, Any]]) -> dict[str, Any]:
    cfg = dict(config or {})
    defaults = dict(_DEFAULT_VALUES)
    raw_defaults = cfg.get("defaults") or {}
    defaults.update(raw_defaults)
    for key in _DEFAULT_VALUES:
        if key in cfg and key not in raw_defaults:
            defaults[key] = cfg[key]
    cfg["defaults"] = defaults
    for key in ("flagged_criteria", "policy_overrides", "legal_holds"):
        cfg.setdefault(key, {})
    return cfg


def load_retention_config(path: str | Path = DEFAULT_RETENTION_PATH) -> dict[str, Any]:
    """Load retention defaults, flagged criteria, overrides, and legal holds."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    defaults = dict(raw.get("defaults") or {})
    defaults.setdefault("transcripts_days", 90)
    defaults.setdefault("verdicts_days", 365)
    defaults.setdefault("flagged_calls_days", 730)
    defaults.setdefault("hold_while_review_open", True)
    defaults.setdefault("hold_dlq_unresolved", True)
    config = {
        "defaults": defaults,
        "flagged_criteria": dict(raw.get("flagged_criteria") or {}),
        "policy_overrides": dict(raw.get("policy_overrides") or {}),
        "legal_holds": dict(raw.get("legal_holds") or {}),
    }
    config.update(defaults)
    return config


def _parse_as_of(value: Any) -> datetime:
    if value is None:
        return datetime.now().replace(microsecond=0)
    if isinstance(value, datetime):
        return value.replace(tzinfo=None, microsecond=0)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    text = str(value).strip()
    if len(text) == 10:
        return datetime.fromisoformat(text)
    return datetime.fromisoformat(text.replace("Z", "+00:00")).replace(tzinfo=None)


def _parse_started_at(value: Any) -> Optional[datetime]:
    if not value:
        return None
    try:
        text = str(value).strip()
        if len(text) == 10:
            return datetime.fromisoformat(text)
        return datetime.fromisoformat(text.replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None


def _days_since(started: Optional[datetime], as_of: datetime) -> Optional[float]:
    if started is None:
        return None
    return (as_of - started).total_seconds() / 86400.0


def _policy_override(config: dict[str, Any], policy_id: str, key: str) -> Optional[float]:
    override = (config.get("policy_overrides") or {}).get(policy_id) or {}
    value = override.get(key)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _set_of(config: dict[str, Any], key: str, subkey: str) -> set[str]:
    values = (config.get(key) or {}).get(subkey) or []
    if isinstance(values, (str, int, float)):
        values = [values]
    return {str(value) for value in values}


def _call_policy_versions(con: sqlite3.Connection) -> dict[str, list[tuple[str, int]]]:
    result: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for call_id, policy_id, version in con.execute(
        "SELECT call_id, policy_id, policy_version FROM verdicts"
    ).fetchall():
        result[str(call_id)].append((str(policy_id), int(version)))
    return result


def _flagged_calls(
    con: sqlite3.Connection,
    config: dict[str, Any],
) -> tuple[set[str], set[str]]:
    flagged: set[str] = set()
    open_review: set[str] = set()

    ledger_states = {
        value.upper() for value in _set_of(config, "flagged_criteria", "ledger_states")
    }
    verdict_values = {
        value.upper() for value in _set_of(config, "flagged_criteria", "verdict_values")
    }
    review_decisions = {
        value.upper() for value in _set_of(config, "flagged_criteria", "review_decisions")
    }

    if ledger_states:
        placeholders = ",".join("?" for _ in ledger_states)
        flagged.update(
            str(row[0])
            for row in con.execute(
                f"SELECT call_id FROM ledger WHERE state IN ({placeholders})",
                sorted(ledger_states),
            ).fetchall()
        )
    if verdict_values:
        placeholders = ",".join("?" for _ in verdict_values)
        flagged.update(
            str(row[0])
            for row in con.execute(
                f"SELECT DISTINCT call_id FROM verdicts WHERE verdict IN ({placeholders})",
                sorted(verdict_values),
            ).fetchall()
        )
    if review_decisions:
        placeholders = ",".join("?" for _ in review_decisions)
        flagged.update(
            str(row[0])
            for row in con.execute(
                "SELECT DISTINCT ri.call_id FROM review_decisions rd "
                "JOIN review_items ri ON ri.item_id = rd.item_id "
                f"WHERE rd.decision IN ({placeholders})",
                sorted(review_decisions),
            ).fetchall()
        )

    flagged.update(
        str(row[0])
        for row in con.execute(
            "SELECT DISTINCT call_id FROM review_items "
            "WHERE status = 'OPEN' OR reason = 'VIOLATION'"
        ).fetchall()
    )
    open_review.update(
        str(row[0])
        for row in con.execute(
            "SELECT DISTINCT call_id FROM review_items WHERE status = 'OPEN'"
        ).fetchall()
    )
    return flagged, open_review


def _dlq_unresolved_calls(con: sqlite3.Connection) -> set[str]:
    return {
        str(row[0])
        for row in con.execute(
            "SELECT call_id FROM dlq_items WHERE status IN ('PENDING','AGED_REVIEW')"
        ).fetchall()
    }


def _legal_hold_calls(con: sqlite3.Connection, config: dict[str, Any]) -> set[str]:
    legal = config.get("legal_holds") or {}
    held: set[str] = {str(value) for value in legal.get("call_ids") or []}
    campaign_ids = {str(value) for value in legal.get("campaign_ids") or []}
    org_ids = {str(value) for value in legal.get("org_ids") or []}
    if campaign_ids:
        placeholders = ",".join("?" for _ in campaign_ids)
        held.update(
            str(row[0])
            for row in con.execute(
                f"SELECT call_id FROM calls WHERE campaign_id IN ({placeholders})",
                sorted(campaign_ids),
            ).fetchall()
        )
    if org_ids:
        placeholders = ",".join("?" for _ in org_ids)
        held.update(
            str(row[0])
            for row in con.execute(
                f"SELECT call_id FROM calls WHERE org_id IN ({placeholders})",
                sorted(org_ids),
            ).fetchall()
        )
    return held


def _effective_transcript_days(
    config: dict[str, Any],
    policy_ids: list[str],
    *,
    flagged: bool,
) -> float:
    defaults = config["defaults"]
    base = float(defaults["transcripts_days"])
    overrides = [
        value
        for policy_id in policy_ids
        if (value := _policy_override(config, policy_id, "transcripts_days")) is not None
    ]
    effective = max(overrides) if overrides else base
    if flagged:
        effective = max(effective, float(defaults["flagged_calls_days"]))
    return effective


def _effective_verdict_days(
    config: dict[str, Any],
    policy_id: str,
    *,
    flagged: bool,
) -> float:
    defaults = config["defaults"]
    value = _policy_override(config, policy_id, "verdicts_days")
    effective = float(value) if value is not None else float(defaults["verdicts_days"])
    if flagged:
        effective = max(effective, float(defaults["flagged_calls_days"]))
    return effective


def purge_expired(
    con: sqlite3.Connection,
    as_of: Any = None,
    dry_run: bool = False,
    *,
    config: Optional[dict[str, Any]] = None,
    retention_config: Optional[dict[str, Any]] = None,
    retention_path: str | Path = DEFAULT_RETENTION_PATH,
    config_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Delete expired transcripts/verdicts while preserving held calls."""
    cfg = _normalize_config(
        config or retention_config or load_retention_config(config_path or retention_path)
    )
    reference = _parse_as_of(as_of)
    defaults = cfg["defaults"]
    flagged_calls, open_review = _flagged_calls(con, cfg)
    dlq_unresolved = _dlq_unresolved_calls(con)
    legal_holds = _legal_hold_calls(con, cfg)
    policies_by_call = _call_policy_versions(con)

    call_rows = con.execute(
        "SELECT call_id, started_at, campaign_id, org_id FROM calls"
    ).fetchall()
    call_ages: dict[str, Optional[float]] = {}
    call_flagged: dict[str, bool] = {}
    held_reasons: dict[str, set[str]] = defaultdict(set)
    for call_id, started_at, campaign_id, org_id in call_rows:
        call_id = str(call_id)
        age = _days_since(_parse_started_at(started_at), reference)
        call_ages[call_id] = age
        is_flagged = call_id in flagged_calls
        call_flagged[call_id] = is_flagged
        if call_id in legal_holds:
            held_reasons[call_id].add("LEGAL_HOLD")
        if is_flagged and age is not None and age < float(defaults["flagged_calls_days"]):
            held_reasons[call_id].add("FLAGGED_RETENTION")
        if _as_bool(defaults.get("hold_while_review_open", True)) and call_id in open_review:
            held_reasons[call_id].add("OPEN_REVIEW")
        if _as_bool(defaults.get("hold_dlq_unresolved", True)) and call_id in dlq_unresolved:
            held_reasons[call_id].add("DLQ_UNRESOLVED")
        if age is None:
            held_reasons[call_id].add("MISSING_STARTED_AT")

    transcript_rows = con.execute(
        "SELECT call_id, created_at FROM transcripts"
    ).fetchall()
    transcript_candidates: list[str] = []
    transcript_held: list[str] = []
    for call_id, created_at in transcript_rows:
        call_id = str(call_id)
        age = _days_since(_parse_started_at(created_at), reference)
        if age is None:
            age = call_ages.get(call_id)
        if call_id in held_reasons:
            transcript_held.append(call_id)
            continue
        if age is None:
            transcript_held.append(call_id)
            continue
        policy_ids = [policy_id for policy_id, _ in policies_by_call.get(call_id, [])]
        days = _effective_transcript_days(
            cfg, policy_ids, flagged=call_flagged.get(call_id, False)
        )
        if age > days:
            transcript_candidates.append(call_id)

    verdict_rows = con.execute(
        "SELECT call_id, policy_id, policy_version, created_at FROM verdicts"
    ).fetchall()
    verdict_candidates: list[tuple[str, str, int]] = []
    verdict_held: list[tuple[str, str, int]] = []
    for call_id, policy_id, version, created_at in verdict_rows:
        call_id, policy_id, version = str(call_id), str(policy_id), int(version)
        age = _days_since(_parse_started_at(created_at), reference)
        if age is None:
            age = call_ages.get(call_id)
        if call_id in held_reasons:
            verdict_held.append((call_id, policy_id, version))
            continue
        if age is None:
            verdict_held.append((call_id, policy_id, version))
            continue
        days = _effective_verdict_days(
            cfg, policy_id, flagged=call_flagged.get(call_id, False)
        )
        if age > days:
            verdict_candidates.append((call_id, policy_id, version))
        else:
            verdict_held.append((call_id, policy_id, version))

    by_policy: Counter[str] = Counter(policy_id for _, policy_id, _ in verdict_candidates)
    by_hold_reason: Counter[str] = Counter(
        reason for reasons in held_reasons.values() for reason in reasons
    )

    if not dry_run:
        with con:
            if transcript_candidates:
                placeholders = ",".join("?" for _ in transcript_candidates)
                con.execute(
                    f"DELETE FROM transcripts WHERE call_id IN ({placeholders})",
                    transcript_candidates,
                )
            if verdict_candidates:
                for call_id, policy_id, version in verdict_candidates:
                    con.execute(
                        "DELETE FROM verdicts WHERE call_id = ? AND policy_id = ? AND policy_version = ?",
                        (call_id, policy_id, version),
                    )

    result = {
        "as_of": reference.isoformat(),
        "dry_run": bool(dry_run),
        "calls_examined": len(call_rows),
        "transcripts_deleted": len(transcript_candidates),
        "verdicts_deleted": len(verdict_candidates),
        "transcripts_held": len(transcript_held),
        "verdicts_held": len(verdict_held),
        "transcript_call_ids": sorted(transcript_candidates),
        "deleted_call_ids": sorted(transcript_candidates),
        "purged_call_ids": sorted(transcript_candidates),
        "held_calls": sorted(held_reasons),
        "retained_call_ids": sorted(held_reasons),
        "verdict_pairs": [list(item) for item in verdict_candidates],
        "held_call_ids": sorted(held_reasons),
        "held_reasons": {call_id: sorted(reasons) for call_id, reasons in held_reasons.items()},
        "held_reason_counts": dict(by_hold_reason),
        "verdicts_by_policy": dict(by_policy),
        "transcripts": len(transcript_candidates),
        "verdicts": len(verdict_candidates),
        "deleted_transcripts": len(transcript_candidates),
        "deleted_verdicts": len(verdict_candidates),
        "calls_held": len(held_reasons),
        "flagged_calls": len(flagged_calls),
        "deleted": {
            "transcripts": len(transcript_candidates),
            "verdicts": len(verdict_candidates),
        },
    }
    if not dry_run and (transcript_candidates or verdict_candidates):
        logger.info(
            "Purged %d transcript(s) and %d verdict(s) as of %s",
            len(transcript_candidates),
            len(verdict_candidates),
            reference.isoformat(),
        )
    return result


def preview_purge(
    con: sqlite3.Connection,
    as_of: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    return purge_expired(con, as_of=as_of, dry_run=True, **kwargs)


def run_purge(
    con: sqlite3.Connection,
    as_of: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    if "config_path" in kwargs and "retention_path" not in kwargs:
        kwargs["retention_path"] = kwargs.pop("config_path")
    return purge_expired(con, as_of=as_of, dry_run=False, **kwargs)


load_retention = load_retention_config
load_retention_policy = load_retention_config
preview = preview_purge
