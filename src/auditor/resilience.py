"""Retry, circuit-breaker, and dead-letter-queue primitives.

The audit worker uses these helpers so a transient provider failure is retried
with full-jitter exponential backoff, a sustained outage opens the circuit
breaker, and calls that still fail are preserved in ``dlq_items``.  DLQ rows
are never deleted: they are replayed, recovered, or escalated to human review.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import random
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Optional

from .ledger import now_iso
from .models import DLQStatus, ReviewReason

logger = logging.getLogger(__name__)

DEFAULT_BASE_DELAY_S = 1.0
DEFAULT_MAX_DELAY_S = 30.0
DEFAULT_MAX_RETRIES = 5
DEFAULT_FAILURE_THRESHOLD = 5
DEFAULT_RECOVERY_TIMEOUT_S = 30.0
DEFAULT_DLQ_ALERT_THRESHOLD = 10

# Short aliases used by callers and tests.
BASE_DELAY = DEFAULT_BASE_DELAY_S
MAX_DELAY = DEFAULT_MAX_DELAY_S
MAX_RETRIES = DEFAULT_MAX_RETRIES
DLQ_ALERT_THRESHOLD = DEFAULT_DLQ_ALERT_THRESHOLD
DEFAULT_DLQ_THRESHOLD = DEFAULT_DLQ_ALERT_THRESHOLD

_DLQ_ALERT_HOOK: Optional[Callable[..., Any]] = None


# ------------------------------------------------------------------ backoff
@dataclass(frozen=True)
class BackoffPolicy:
    """Full-jitter exponential backoff configuration.

    ``delay(retry_index)`` returns ``uniform(0, min(cap, base * 2**retry_index))``.
    Retry index 0 is the delay before the first retry.
    """

    base: float = DEFAULT_BASE_DELAY_S
    cap: float = DEFAULT_MAX_DELAY_S
    max_retries: int = DEFAULT_MAX_RETRIES
    rng: Optional[random.Random] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "base", max(0.0, float(self.base)))
        object.__setattr__(self, "cap", max(0.0, float(self.cap)))
        object.__setattr__(self, "max_retries", max(0, int(self.max_retries)))

    def ceiling(self, retry_index: int) -> float:
        index = max(0, int(retry_index))
        try:
            exponential = self.base * (2.0 ** index)
        except OverflowError:
            exponential = self.cap
        return min(self.cap, exponential)

    def delay(self, retry_index: int) -> float:
        ceiling = self.ceiling(retry_index)
        if ceiling <= 0:
            return 0.0
        source = self.rng or random
        return float(source.uniform(0.0, ceiling))

    def delays(self, count: Optional[int] = None) -> list[float]:
        total = self.max_retries if count is None else max(0, int(count))
        return [self.delay(i) for i in range(total)]


# Compatibility aliases: some callers use these names.
Backoff = BackoffPolicy
ExponentialBackoff = BackoffPolicy


def full_jitter_delay(
    retry_index: int,
    base: float = DEFAULT_BASE_DELAY_S,
    cap: float = DEFAULT_MAX_DELAY_S,
    rng: Optional[random.Random] = None,
) -> float:
    """Return one full-jitter delay for a zero-based retry index."""
    return BackoffPolicy(base=base, cap=cap, rng=rng).delay(retry_index)


def compute_backoff(
    retry_index: int,
    base: float = DEFAULT_BASE_DELAY_S,
    cap: float = DEFAULT_MAX_DELAY_S,
    rng: Optional[random.Random] = None,
) -> float:
    """Alias for :func:`full_jitter_delay`."""
    return full_jitter_delay(retry_index, base=base, cap=cap, rng=rng)


backoff_delay = compute_backoff
full_jitter = full_jitter_delay
backoff_with_jitter = full_jitter_delay


def _is_retryable(exc: BaseException, retry_on: tuple[type[BaseException], ...]) -> bool:
    return bool(retry_on) and isinstance(exc, retry_on)


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


async def _notify_retry(
    on_retry: Optional[Callable[..., Any]],
    exc: BaseException,
    retry_index: int,
    delay: float,
) -> None:
    if on_retry is None:
        return
    for args in ((exc, retry_index, delay), (exc, retry_index), (exc,)):
        try:
            await _maybe_await(on_retry(*args))
            return
        except TypeError:
            continue


async def retry_async(
    func: Callable[..., Any],
    *args: Any,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base: float = DEFAULT_BASE_DELAY_S,
    cap: float = DEFAULT_MAX_DELAY_S,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
    non_retryable: tuple[type[BaseException], ...] = (),
    on_retry: Optional[Callable[..., Any]] = None,
    sleep: Callable[[float], Any] = asyncio.sleep,
    rng: Optional[random.Random] = None,
    base_delay: Optional[float] = None,
    max_delay: Optional[float] = None,
    retry_if: Optional[Callable[[BaseException], bool]] = None,
    **kwargs: Any,
) -> Any:
    """Call ``func`` with retries and full-jitter exponential backoff.

    ``max_retries`` counts retries after the initial attempt, so the maximum
    number of attempts is ``max_retries + 1``.
    """
    if base_delay is not None:
        base = base_delay
    if max_delay is not None:
        cap = max_delay
    policy = BackoffPolicy(
        base=base,
        cap=cap,
        max_retries=max(0, int(max_retries)),
        rng=rng,
    )

    attempt = 0
    while True:
        try:
            return await _maybe_await(func(*args, **kwargs))
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            if isinstance(exc, non_retryable) or not _is_retryable(exc, retry_on):
                raise
            if retry_if is not None and not retry_if(exc):
                raise
            if attempt >= policy.max_retries:
                raise
            delay = policy.delay(attempt)
            await _notify_retry(on_retry, exc, attempt, delay)
            await _maybe_await(sleep(delay))
            attempt += 1


with_retry = retry_async
retry = retry_async
retry_with_backoff = retry_async


# ------------------------------------------------------------------ circuit
class CircuitState(str, Enum):
    """States of an async circuit breaker."""

    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class CircuitOpenError(RuntimeError):
    """Raised when the breaker refuses a call because the circuit is open."""


CircuitBreakerOpenError = CircuitOpenError
BreakerState = CircuitState


class CircuitBreaker:
    """Async circuit breaker with CLOSED -> OPEN -> HALF_OPEN -> CLOSED flow."""

    def __init__(
        self,
        failure_threshold: int = DEFAULT_FAILURE_THRESHOLD,
        recovery_timeout: float = DEFAULT_RECOVERY_TIMEOUT_S,
        expected_exception: tuple[type[BaseException], ...] | type[BaseException] = Exception,
        *,
        cooldown: Optional[float] = None,
        reset_timeout: Optional[float] = None,
        threshold: Optional[int] = None,
        timeout: Optional[float] = None,
        expected_exceptions: Optional[tuple[type[BaseException], ...]] = None,
        half_open_max_calls: int = 1,
        clock: Callable[[], float] = time.monotonic,
        name: str = "circuit",
    ) -> None:
        if threshold is not None:
            failure_threshold = threshold
        if timeout is not None:
            recovery_timeout = timeout
        if cooldown is not None:
            recovery_timeout = cooldown
        if reset_timeout is not None:
            recovery_timeout = reset_timeout
        if expected_exceptions is not None:
            expected_exception = expected_exceptions
        if isinstance(expected_exception, type):
            expected_exception = (expected_exception,)
        self.failure_threshold = max(1, int(failure_threshold))
        self.recovery_timeout = max(0.0, float(recovery_timeout))
        self.expected_exception = tuple(expected_exception) or (Exception,)
        self.half_open_max_calls = max(1, int(half_open_max_calls))
        self._clock = clock
        self.name = name
        self._state = CircuitState.CLOSED
        self._failures = 0
        self._opened_at: Optional[float] = None
        self._half_open_in_flight = 0
        self._lock: Optional[asyncio.Lock] = None
        self._lock_loop: Any = None

    def _get_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    @property
    def state(self) -> CircuitState:
        self._maybe_half_open()
        return self._state

    @property
    def current_state(self) -> CircuitState:
        return self.state

    def get_state(self) -> CircuitState:
        return self.state

    @property
    def failure_count(self) -> int:
        return self._failures

    @property
    def failures(self) -> int:
        return self._failures

    @property
    def is_closed(self) -> bool:
        return self.state == CircuitState.CLOSED

    @property
    def is_open(self) -> bool:
        return self.state == CircuitState.OPEN

    @property
    def is_half_open(self) -> bool:
        return self.state == CircuitState.HALF_OPEN

    def _maybe_half_open(self) -> None:
        if self._state != CircuitState.OPEN or self._opened_at is None:
            return
        if self._clock() - self._opened_at >= self.recovery_timeout:
            self._state = CircuitState.HALF_OPEN
            self._half_open_in_flight = 0

    def allow_request(self) -> bool:
        """Return True if a request may be attempted now (does not reserve it)."""
        state = self.state
        if state == CircuitState.CLOSED:
            return True
        if state == CircuitState.HALF_OPEN:
            return self._half_open_in_flight < self.half_open_max_calls
        return False

    can_attempt = allow_request

    def _acquire_slot(self) -> None:
        self._maybe_half_open()
        if self._state == CircuitState.OPEN:
            raise CircuitOpenError(f"{self.name} circuit is OPEN")
        if self._state == CircuitState.HALF_OPEN:
            if self._half_open_in_flight >= self.half_open_max_calls:
                raise CircuitOpenError(f"{self.name} circuit is HALF_OPEN and probe is in flight")
            self._half_open_in_flight += 1

    async def acquire(self) -> None:
        async with self._get_lock():
            self._acquire_slot()

    def _record_success_unlocked(self) -> None:
        self._failures = 0
        self._half_open_in_flight = 0
        self._opened_at = None
        self._state = CircuitState.CLOSED

    def _record_failure_unlocked(self) -> None:
        self._failures += 1
        if self._state == CircuitState.HALF_OPEN:
            self._state = CircuitState.OPEN
            self._opened_at = self._clock()
            self._half_open_in_flight = 0
            return
        if self._failures >= self.failure_threshold:
            self._state = CircuitState.OPEN
            self._opened_at = self._clock()

    def record_success(self, *args: Any, **kwargs: Any) -> None:
        self._record_success_unlocked()

    def record_failure(self, *args: Any, **kwargs: Any) -> None:
        self._record_failure_unlocked()

    def release(self, success: bool) -> None:
        if success:
            self.record_success()
        else:
            self.record_failure()

    async def call(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Execute ``func`` under breaker protection."""
        async with self._get_lock():
            self._acquire_slot()
        try:
            result = await _maybe_await(func(*args, **kwargs))
        except asyncio.CancelledError:
            async with self._get_lock():
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
            raise
        except BaseException as exc:
            if isinstance(exc, self.expected_exception):
                async with self._get_lock():
                    self._record_failure_unlocked()
            else:
                async with self._get_lock():
                    self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
            raise
        async with self._get_lock():
            self._record_success_unlocked()
        return result

    execute = call

    async def __aenter__(self) -> "CircuitBreaker":
        await self.acquire()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None:
            self.record_failure()
        else:
            self.record_success()

    def reset(self) -> None:
        self._state = CircuitState.CLOSED
        self._failures = 0
        self._opened_at = None
        self._half_open_in_flight = 0

    async def areset(self) -> None:
        async with self._get_lock():
            self.reset()

    def __repr__(self) -> str:
        return (
            f"CircuitBreaker(name={self.name!r}, state={self.state.value!r}, "
            f"failures={self._failures}, threshold={self.failure_threshold})"
        )


# ------------------------------------------------------------------ dlq helpers
def _parse_ts(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        try:
            dt = datetime.fromisoformat(str(value))
        except (TypeError, ValueError):
            return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _now_dt(now: Optional[datetime | str] = None) -> datetime:
    if now is None:
        return datetime.now().replace(microsecond=0)
    parsed = _parse_ts(now)
    return parsed or datetime.now().replace(microsecond=0)


def _run_in_tx(con: sqlite3.Connection, fn: Callable[[], Any]) -> Any:
    if con.in_transaction:
        con.execute("SAVEPOINT resilience_sp")
        try:
            result = fn()
        except Exception:
            con.execute("ROLLBACK TO SAVEPOINT resilience_sp")
            con.execute("RELEASE SAVEPOINT resilience_sp")
            raise
        con.execute("RELEASE SAVEPOINT resilience_sp")
        return result
    with con:
        return fn()


def _ensure_call_row(con: sqlite3.Connection, call_id: str, ts: str) -> None:
    row = con.execute("SELECT 1 FROM calls WHERE call_id = ?", (call_id,)).fetchone()
    if row is None:
        con.execute(
            "INSERT INTO calls (call_id, started_at, source) VALUES (?,?,?)",
            (call_id, ts, "dlq"),
        )


def _dlq_row_dict(row: Any) -> dict[str, Any]:
    if row is None:
        return {}
    return {
        "call_id": row[0],
        "attempt_count": int(row[1]),
        "replay_count": int(row[2]),
        "first_failed_at": row[3],
        "last_failed_at": row[4],
        "last_error": row[5],
        "next_retry_at": row[6],
        "status": row[7],
    }


def push_dlq(
    con: sqlite3.Connection,
    call_id: str,
    error: Any,
    *,
    now: Optional[datetime | str] = None,
    next_retry_at: Optional[datetime | str] = None,
) -> dict[str, Any]:
    """Insert or update a dead-letter row and return its current values.

    ``attempt_count`` is incremented on every failure.  Existing rows are
    re-opened as PENDING; records are never deleted.
    """
    if not call_id:
        raise ValueError("call_id is required")
    ts = (now.isoformat() if isinstance(now, datetime) else str(now)) if now else now_iso()
    retry_at = (
        next_retry_at.isoformat()
        if isinstance(next_retry_at, datetime)
        else (str(next_retry_at) if next_retry_at is not None else None)
    )
    message = str(error) if error is not None else ""
    if not message and isinstance(error, BaseException):
        message = type(error).__name__
    message = message[:4000]

    def _op() -> dict[str, Any]:
        _ensure_call_row(con, call_id, ts)
        con.execute(
            "INSERT INTO dlq_items "
            "(call_id, attempt_count, replay_count, first_failed_at, last_failed_at, "
            " last_error, next_retry_at, status) "
            "VALUES (?,?,?,?,?,?,?,?) "
            "ON CONFLICT(call_id) DO UPDATE SET "
            "  attempt_count = dlq_items.attempt_count + 1, "
            "  last_failed_at = excluded.last_failed_at, "
            "  last_error = excluded.last_error, "
            "  next_retry_at = excluded.next_retry_at, "
            "  status = 'PENDING'",
            (call_id, 1, 0, ts, ts, message, retry_at, DLQStatus.PENDING.value),
        )
        row = con.execute(
            "SELECT call_id, attempt_count, replay_count, first_failed_at, "
            "last_failed_at, last_error, next_retry_at, status "
            "FROM dlq_items WHERE call_id = ?",
            (call_id,),
        ).fetchone()
        return _dlq_row_dict(row)

    return _run_in_tx(con, _op)


def set_dlq_alert_hook(hook: Optional[Callable[..., Any]]) -> None:
    """Install a process-wide DLQ alert callback."""
    global _DLQ_ALERT_HOOK
    _DLQ_ALERT_HOOK = hook


def _invoke_alert_hook(
    hook: Optional[Callable[..., Any]],
    stats: dict[str, Any],
    threshold: int,
) -> None:
    callback = hook or _DLQ_ALERT_HOOK
    if callback is None:
        return
    try:
        callback(stats)
    except TypeError:
        callback(stats, threshold)


def get_dlq_stats(
    con: sqlite3.Connection,
    alert_threshold: Optional[int] = None,
    alert_hook: Optional[Callable[..., Any]] = None,
    now: Optional[datetime | str] = None,
    *,
    threshold: Optional[int] = None,
    on_alert: Optional[Callable[..., Any]] = None,
    alert_callback: Optional[Callable[..., Any]] = None,
) -> dict[str, Any]:
    """Return DLQ counts, ages, and threshold-alert state.

    A warning is logged and the optional hook is invoked when unresolved items
    reach ``alert_threshold``.
    """
    if threshold is not None:
        alert_threshold = threshold
    if on_alert is not None:
        alert_hook = on_alert
    if alert_callback is not None:
        alert_hook = alert_callback
    threshold = (
        DEFAULT_DLQ_ALERT_THRESHOLD
        if alert_threshold is None
        else max(0, int(alert_threshold))
    )
    counts = {status.value: 0 for status in DLQStatus}
    for status, count in con.execute(
        "SELECT status, COUNT(*) FROM dlq_items GROUP BY status"
    ).fetchall():
        counts[str(status)] = int(count)
    total = sum(counts.values())
    pending = counts.get(DLQStatus.PENDING.value, 0)
    aged_review = counts.get(DLQStatus.AGED_REVIEW.value, 0)
    recovered = counts.get(DLQStatus.RECOVERED.value, 0)
    unresolved = pending + aged_review

    oldest_row = con.execute(
        "SELECT MIN(first_failed_at), MAX(attempt_count), MAX(replay_count) "
        "FROM dlq_items WHERE status IN ('PENDING','AGED_REVIEW')"
    ).fetchone()
    oldest_raw, max_attempts, max_replays = oldest_row if oldest_row else (None, 0, 0)
    ref = _now_dt(now)
    oldest_dt = _parse_ts(oldest_raw)
    oldest_age_hours = (
        max(0.0, (ref - oldest_dt).total_seconds() / 3600.0) if oldest_dt else 0.0
    )

    alert = unresolved >= max(1, threshold)
    stats: dict[str, Any] = {
        "total": total,
        "count": total,
        "total_count": total,
        "pending": pending,
        "pending_count": pending,
        "aged_review": aged_review,
        "aged_review_count": aged_review,
        "recovered": recovered,
        "recovered_count": recovered,
        "unresolved": unresolved,
        "unresolved_count": unresolved,
        "status_counts": dict(counts),
        "oldest_age_hours": round(oldest_age_hours, 3),
        "max_attempt_count": int(max_attempts or 0),
        "max_replay_count": int(max_replays or 0),
        "alert_threshold": threshold,
        "alert": alert,
        "alert_triggered": alert,
    }
    if alert:
        logger.warning(
            "DLQ alert: %d unresolved item(s) (threshold=%d, pending=%d, aged_review=%d)",
            unresolved,
            threshold,
            pending,
            aged_review,
        )
        _invoke_alert_hook(alert_hook, stats, threshold)
    return stats


def _breaker_allows(breaker: Any) -> bool:
    if breaker is None:
        return True
    state = getattr(breaker, "state", None)
    if callable(state):
        state = state()
    if isinstance(state, CircuitState):
        return state == CircuitState.CLOSED
    if state is not None:
        return str(state) in (CircuitState.CLOSED.value, "closed")
    closed = getattr(breaker, "is_closed", None)
    if callable(closed):
        return bool(closed())
    return bool(closed) if closed is not None else True


def _enqueue(queue: Any, call_id: str) -> None:
    if queue is None:
        return
    put_nowait = getattr(queue, "put_nowait", None)
    if callable(put_nowait):
        put_nowait(call_id)
        return
    put = getattr(queue, "put", None)
    if not callable(put):
        raise TypeError("queue must provide put_nowait() or put()")
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError as exc:
        raise RuntimeError("queue only supports async put(); call from a running loop") from exc
    loop.create_task(put(call_id))


def get_dlq_items(
    con: sqlite3.Connection,
    *,
    status: Optional[str | DLQStatus] = None,
) -> list[dict[str, Any]]:
    """Return DLQ rows, optionally filtered by status."""
    sql = (
        "SELECT call_id, attempt_count, replay_count, first_failed_at, "
        "last_failed_at, last_error, next_retry_at, status FROM dlq_items"
    )
    params: tuple[Any, ...] = ()
    if status is not None:
        sql += " WHERE status = ?"
        params = (status.value if isinstance(status, DLQStatus) else str(status),)
    sql += " ORDER BY first_failed_at ASC, call_id ASC"
    return [_dlq_row_dict(row) for row in con.execute(sql, params).fetchall()]


def replay_dlq(
    con: sqlite3.Connection,
    queue: Any,
    breaker: Any = None,
    max_items: Optional[int] = None,
    *,
    now: Optional[datetime | str] = None,
    respect_next_retry: bool = True,
) -> int:
    """Requeue PENDING DLQ calls, but only while the breaker is CLOSED.

    The ledger transition FAILED -> RECEIVED is committed before the call is
    placed on the queue.  Returns the number of calls requeued.
    """
    if not _breaker_allows(breaker):
        logger.warning("DLQ replay skipped: circuit breaker is not CLOSED")
        return 0

    ref = _now_dt(now)
    ref_s = ref.replace(microsecond=0).isoformat()
    sql = "SELECT call_id, next_retry_at FROM dlq_items WHERE status = 'PENDING'"
    params: list[Any] = []
    if respect_next_retry:
        sql += " AND (next_retry_at IS NULL OR next_retry_at <= ?)"
        params.append(ref_s)
    sql += " ORDER BY first_failed_at ASC, call_id ASC"
    if max_items is not None:
        sql += " LIMIT ?"
        params.append(max(0, int(max_items)))
    rows = con.execute(sql, tuple(params)).fetchall()

    requeued: list[str] = []
    for call_id, _next_retry in rows:
        if not _breaker_allows(breaker):
            break
        try:
            state = con.execute(
                "SELECT state FROM ledger WHERE call_id = ?", (call_id,)
            ).fetchone()
            current = str(state[0]) if state else None
            if current == "FAILED":
                with con:
                    con.execute(
                        "UPDATE ledger SET state='RECEIVED', reason='DLQ_REPLAY', updated_at=? "
                        "WHERE call_id=? AND state='FAILED'",
                        (ref_s, call_id),
                    )
            elif current not in (None, "RECEIVED", "TRANSCRIBED"):
                logger.warning("Skipping DLQ replay for %s in terminal state %s", call_id, current)
                continue
            with con:
                con.execute(
                    "UPDATE dlq_items SET replay_count = replay_count + 1, "
                    "next_retry_at = NULL WHERE call_id = ? AND status = 'PENDING'",
                    (call_id,),
                )
            _enqueue(queue, call_id)
            requeued.append(call_id)
        except Exception:
            logger.exception("Failed to requeue DLQ call %s", call_id)
    if requeued:
        logger.info("Requeued %d DLQ call(s)", len(requeued))
    return len(requeued)


async def replay_dlq_async(
    con: sqlite3.Connection,
    queue: Any,
    **kwargs: Any,
) -> int:
    """Async variant for queues that only expose ``await queue.put(...)``."""
    if not _breaker_allows(kwargs.get("breaker")):
        return 0
    # The synchronous implementation is safe for asyncio.Queue; this wrapper is
    # provided for symmetry with callers that expect an awaitable.
    return replay_dlq(con, queue, **kwargs)


def escalate_aged_dlq(
    con: sqlite3.Connection,
    max_replays: int = 3,
    max_age_hours: float = 24.0,
    *,
    now: Optional[datetime | str] = None,
) -> int:
    """Move over-replayed or old DLQ rows to human review as DLQ_AGED.

    The ``dlq_items`` row is retained and marked AGED_REVIEW; a review item is
    inserted idempotently.  Returns the number of rows escalated.
    """
    ref = _now_dt(now)
    rows = con.execute(
        "SELECT call_id, replay_count, first_failed_at FROM dlq_items "
        "WHERE status = 'PENDING' ORDER BY first_failed_at ASC, call_id ASC"
    ).fetchall()
    escalated: list[str] = []
    for call_id, replay_count, first_failed_at in rows:
        first_dt = _parse_ts(first_failed_at)
        age_hours = (
            max(0.0, (ref - first_dt).total_seconds() / 3600.0) if first_dt else 0.0
        )
        if int(replay_count or 0) < max_replays and age_hours < max_age_hours:
            continue
        with con:
            con.execute(
                "UPDATE dlq_items SET status = 'AGED_REVIEW', next_retry_at = NULL "
                "WHERE call_id = ? AND status = 'PENDING'",
                (call_id,),
            )
            con.execute(
                "INSERT OR IGNORE INTO review_items (call_id, reason, status, created_at) "
                "VALUES (?,?,?,?)",
                (call_id, ReviewReason.DLQ_AGED.value, "OPEN", ref.replace(microsecond=0).isoformat()),
            )
        escalated.append(call_id)
    if escalated:
        logger.warning("Escalated %d aged DLQ item(s) to human review", len(escalated))
    return len(escalated)


def mark_dlq_recovered(con: sqlite3.Connection, call_id: str) -> int:
    """Mark a DLQ row RECOVERED after a successful replay (row is retained)."""
    with con:
        cur = con.execute(
            "UPDATE dlq_items SET status = 'RECOVERED', next_retry_at = NULL "
            "WHERE call_id = ? AND status IN ('PENDING','AGED_REVIEW')",
            (call_id,),
        )
        return cur.rowcount
