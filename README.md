# Yubi Challenge – Problem 4: AI Voice Agent Safety & Invariant Verification

A passive, post-call audit pipeline for outbound loan-collections voice agents.
Every call transcript is audited against versioned policies, and every call
ends in an accounted-for terminal state.

## Quick start

```bash
# Offline demo: seeds data/sample and audits it with the deterministic client.
make run

# Tests and local review UI.
make test
make ui          # http://localhost:8000
```

`make run` seeds `data/sample` automatically when the database has no calls.
No provider key is required; the default `CLIENT=heuristic` is fully offline.

To use a real provider, copy `.env.example` to `.env`, set one key, and run:

```bash
make run CLIENT=aicredits
# or: make run CLIENT=openai
```

Docker:

```bash
docker build -t compliance-auditor .
docker run --rm compliance-auditor                 # same as make run
docker run --rm -p 8000:8000 compliance-auditor ui # review UI on :8000
```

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
- The LLM client is provider-agnostic; local runs read the untracked `.env` file.

## LLM clients and benchmark

The auditor reads provider keys from the process environment. For local runs,
copy `.env.example` to `.env` and fill in one key.

- `openai` - OpenAI chat-completions API, strict JSON schema.
- `anthropic` - pinned `claude-3-5-haiku-20241022`, temperature 0, JSON-only.
- `gemini` - Gemini's OpenAI-compatible endpoint.
- `heuristic` - deterministic offline client, no key.
- `replay` - replays fixtures generated with `--record-fixtures`.
- `stub` - load-test client with configurable latency, timeouts and HTTP 429s.

```bash
cp .env.example .env
# set AICREDITS_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY, or GEMINI_API_KEY
PYTHONPATH=src python -m auditor.benchmark
```

Defaults:
- calls: `data/sample/test.jsonl`
- client: `auto` (AICredits, OpenAI, Anthropic, or Gemini, based on the configured key)
- output: `data/results/benchmark.json` (committed)

Useful variants:

```bash
# Cheapest OpenAI model
PYTHONPATH=src python -m auditor.benchmark --model gpt-4.1-nano

# Gemini
PYTHONPATH=src python -m auditor.benchmark --client gemini

# AICredits (OpenAI-compatible gateway, INR wallet)
PYTHONPATH=src python -m auditor.benchmark --client aicredits

# Offline prompt-style comparison
PYTHONPATH=src python -m auditor.benchmark --client heuristic

# Larger generated benchmark set (gitignored)
PYTHONPATH=src python -m synth.benchmark --n 180
PYTHONPATH=src python -m auditor.benchmark --calls data/benchmark/bench.jsonl
```

Optional overrides: `OPENAI_MODEL`, `OPENAI_BASE_URL`, `GEMINI_MODEL`,
`GEMINI_BASE_URL`, `ANTHROPIC_MODEL`, `AICREDITS_MODEL`, `AICREDITS_BASE_URL`.

AICredits uses its own `AICREDITS_API_KEY` (starts with `sk-`) and model IDs
with a provider prefix, such as `openai/gpt-4.1-mini`. Its base URL is
`https://api.aicredits.in/v1`.

The `--cache-db` flag wraps the provider in a SQLite response cache. Cache
hits cost no tokens. Use `--cache-key-mode content` to deduplicate identical
prompts across different calls; the default `call` mode keeps strict per-call
provenance. Per-call latency, token counts, errors, and p50/p95/p99 latency
are stored in `llm_calls`; inspect them with:

```bash
PYTHONPATH=src python -m auditor.cache --db data/cache/llm.sqlite
```

`verdicts.latency_ms` also stores the LLM latency for each policy verdict.

Cost is computed from actual token usage using `PRICING_BY_MODEL` in
`src/auditor/benchmark.py`. Override with `--pricing-input` and
`--pricing-output` if your contract differs.

## Load testing

```bash
make loadtest
# or explicitly:
PYTHONPATH=src python -m auditor.loadtest --n 100000 --concurrency 1000
```

The 100k phase measures provider-facing async concurrency, throughput and
p50/p95/p99 latency. A bounded real-pipeline phase then exercises ingestion,
audit workers, DLQ replay/recovery, and final ledger reconciliation.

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

```bash
make reaudit ARGS="--policy no_threats --since 2026-11-01 --until 2026-11-30 --dry-run"
```

Options: `--policy` (repeatable), `--since/--until` (call start time),
`--no-dependents`, `--dry-run` (prints affected calls and estimated LLM calls),
`--rate-limit N`. Dependents of a changed policy are included by default.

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
  precision analysis.

Known limitation: the UI has no authentication. It is meant for local demo
use, and a deployment would put it behind the company's SSO.

## Repository map

| Path | Contents |
|---|---|
| `config/` | Policies, policy dependencies, retention periods |
| `data/` | Synthetic sample calls and committed benchmark results; generated benchmark inputs and replay fixtures are gitignored |
| `src/auditor/` | The audit pipeline (ingest, rules, LLM funnel, ledger, resilience, re-audit) |
| `src/synth/` | Seeded synthetic call generator and violation/noise injection |
| `src/ui/` | The two web pages |
| `tests/` | Unit, invariant, adversarial, load, and UI tests |
| `Dockerfile` | Pinned Python image and default `make run` entrypoint |

A file-by-file description is in [`docs/STRUCTURE.md`](docs/STRUCTURE.md).
