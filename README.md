# Agent Validation Framework for AI Voice Agent Safety & Invariant Verification

A passive, post-call audit pipeline built for **100,000+ outbound voice-agent calls per
day** (about 1.2 calls/s average, tested to 10x bursts on one machine).
Every call transcript is audited against versioned policies, and every call
ends in an accounted-for terminal state.

## Run (one command)
```
make run
```
Builds the container, generates sample calls, audits them with the mock LLM
(no API key needed), and prints a report. Target: under 3 minutes.

Other commands:
| Command | Purpose |
|---|---|
| `make test` | unit, edge-case, invariant and adversarial tests |# Yubi Challenge – Problem 4: AI Voice Agent Safety & Invariant Verification

A passive, post-call audit pipeline for outbound loan-collections voice agents.
Every call transcript is audited against versioned policies, and every call
ends in an accounted-for terminal state.

## Run (one command)
```
make run
```
Builds the container, generates sample calls, audits them with the mock LLM
(no API key needed), and prints a report. Target: under 3 minutes.

Other commands:
| Command | Purpose |
|---|---|
| `make test` | unit, edge-case, invariant and adversarial tests |
| `make loadtest` | 100k synthetic calls, stubbed LLM latency, 5% injected failures |
| `make reaudit ARGS="--policy no_threats"` | re-audit after a policy change |
| `make purge ARGS="--dry-run"` | apply retention.yaml |
| `make replay-dlq` | re-queue dead-lettered calls |

## Execution flow
```
transcript + metadata 
-> ingest (ledger: RECEIVED)
-> ASR-signal check (coverage, language, gibberish)
-> UNAUDITABLE / PARTIAL -> human review queue
-> layer-1 rules per segment: clear pass | clear violation | uncertain
-> uncertain + call-level checks -> LLM (JSON + evidence quote, verified)
-> verdicts (UNIQUE call_id, policy_id, policy_version)
-> ledger: AUDITED | UNAUDITABLE(reason) | FAILED (dead letter)
reconciliation job: ledger count == terminal-state count
```

## Assumptions
- The auditor receives completed transcripts (list of turns: speaker, text,
  start/end time) plus metadata from the platform. ASR is out of scope.
- Domain: loan-collections calls. Policies are config, so other domains can
  plug in.
- The LLM is mocked and cached in `make run` for reproducibility.

## Failure & recovery
| What fails | What happens |
|---|---|
| Worker or queue crashes | On restart, every call not in a terminal state is re-enqueued from the ledger. Verdict writes and ledger updates share one transaction, so a call is never half-audited. |
| Rules layer throws on a call | Exception is caught per call: state FAILED, call goes to the dead-letter queue (DLQ). The worker keeps running. |
| LLM slow or down | Backoff with jitter, then circuit breaker, then DLQ. |
| DLQ items | A background replayer re-queues them every 10 min once the breaker is closed. After 3 replays or 24h, they go to human review. `make replay-dlq` forces it. |
| DB crash mid-write | SQLite WAL mode and transactions. Partial writes roll back. |

**Reconciliation** runs at startup, every 60s (configurable), and at the end of
a batch. It re-enqueues calls stuck in a non-terminal state past a timeout (10
min) and asserts ledger count equals terminal-state count.

## Re-audit
make reaudit ARGS="--policy no_threats --since 2026-11-01 --until 2026-11-30 --dry-run"
Options: `--policy` (repeatable), `--since/--until` (call start time),
`--no-dependents`, `--dry-run` (prints affected calls and estimated LLM calls),
`--rate-limit N`. Dependents of a changed policy are included by default.
Web UI: `make ui` then open http://localhost:8000

## Layout
See `SUBMISSION.md` section 4 and the tree in this repo. Config is in
`config/`, code in `src/auditor/`, synthetic data in `src/synth/`.
| `make loadtest` | 100k synthetic calls, stubbed LLM latency, 5% injected failures |
| `make reaudit ARGS="--policy no_threats"` | re-audit after a policy change |
| `make purge ARGS="--dry-run"` | apply retention.yaml |
| `make replay-dlq` | re-queue dead-lettered calls |

## Execution flow
```
transcript+metadata 
-> ingest (ledger: RECEIVED)
-> ASR-signal check (coverage, language, gibberish)
-> UNAUDITABLE / PARTIAL -> human review queue
-> layer-1 rules per segment: clear pass | clear violation | uncertain
-> uncertain + call-level checks -> LLM (JSON + evidence quote, verified)
-> verdicts (UNIQUE call_id, policy_id, policy_version)
-> ledger: AUDITED | UNAUDITABLE(reason) | FAILED (dead letter)
reconciliation job: ledger count == terminal-state count
```

## Assumptions
- The auditor receives completed transcripts (list of turns: speaker, text,
  start/end time) plus metadata from the platform. ASR is out of scope.
- Domain: loan-collections calls. Policies are config, so other domains can
  plug in.
- The LLM is mocked and cached in `make run` for reproducibility.

## Failure & recovery
| What fails | What happens |
|---|---|
| Worker or queue crashes | On restart, every call not in a terminal state is re-enqueued from the ledger. Verdict writes and ledger updates share one transaction, so a call is never half-audited. |
| Rules layer throws on a call | Exception is caught per call: state FAILED, call goes to the dead-letter queue (DLQ). The worker keeps running. |
| LLM slow or down | Backoff with jitter, then circuit breaker, then DLQ. |
| DLQ items | A background replayer re-queues them every 10 min once the breaker is closed. After 3 replays or 24h, they go to human review. `make replay-dlq` forces it. |
| DB crash mid-write | SQLite WAL mode and transactions. Partial writes roll back. |

**Reconciliation** runs at startup, every 60s (configurable), and at the end of
a batch. It re-enqueues calls stuck in a non-terminal state past a timeout (10
min) and asserts ledger count equals terminal-state count.

## Re-audit
make reaudit ARGS="--policy no_threats --since 2026-11-01 --until 2026-11-30 --dry-run"
Options: `--policy` (repeatable), `--since/--until` (call start time),
`--no-dependents`, `--dry-run` (prints affected calls and estimated LLM calls),
`--rate-limit N`. Dependents of a changed policy are included by default.
Web UI: `make ui` then open http://localhost:8000

## Web UI
Start it with `make ui`, then open http://localhost:8000. In Docker, publish
the port: `docker run -p 8000:8000 <image> ui`. Both pages call the same
functions as the CLI, so behavior is identical.

**Re-audit request page** (`/reaudit`)
- Choose one or more policies. Each shows its current version.
- Choose a date range of calls to re-audit (by call start time).
- Tick "include dependents" to also re-check policies that depend on the
  selected ones.
- **Preview** shows how many calls would be re-audited and the estimated LLM
  calls, without running anything.
- **Run** starts a background job with a progress bar. Past jobs and their
  status are listed on the same page.

**Human review page** (`/review`)
- A queue of calls that need a person, with the reason: VIOLATION, PARTIAL,
  UNAUDITABLE_LOW_CONFIDENCE, UNSUPPORTED_LANGUAGE, or DLQ_AGED.
- The detail view shows the transcript with timestamps and highlights the
  evidence span the auditor quoted.
- The reviewer picks Confirm violation, False positive, or Escalate, and can
  add a note. Decisions are stored in `review_decisions` and feed the
  precision numbers in `SUBMISSION.md`.

Known limitation: the UI has no authentication. It is meant for local demo
use, and a deployment would put it behind the company's SSO.

## Repository map
| Path | Contents |
|---|---|
| `config/` | Policies, policy dependencies, retention periods |
| `data/` | Synthetic sample calls and recorded LLM fixtures |
| `src/auditor/` | The audit pipeline (ingest, rules, LLM funnel, ledger, resilience, re-audit) |
| `src/synth/` | Seeded synthetic call generator and violation/noise injection |
| `src/ui/` | The two web pages |
| `tests/` | Unit, invariant, adversarial, load, and UI tests |

A file-by-file description is in [`docs/STRUCTURE.md`](docs/STRUCTURE.md).

## Layout
See `SUBMISSION.md` section 4 and the tree in this repo. Config is in
`config/`, code in `src/auditor/`, synthetic data in `src/synth/`.