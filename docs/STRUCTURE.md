# Repository Map

## Top level
| Path | Purpose |
|---|---|
| `README.md` | What it is, the one-command run, flow, assumptions, failure handling, re-audit |
| `SUBMISSION.md` | The 800-word technical write-up in the required template |
| `Dockerfile` | Pinned base image plus pinned dependency install; builds and runs the solution |
| `Makefile` | Shortcuts: `run`, `test`, `loadtest`, `reaudit`, `replay-dlq`, `purge`, `ui` |
| `pyproject.toml` | Project metadata and the dependencies we asked for |
| `requirements.lock` | Exact pinned versions of every dependency, including transitive ones |

## config/
Behavior lives in config, not in code, so other domains can plug in.
| File | Purpose |
|---|---|
| `policies.yaml` | Each policy: ID, version, type (local or call-level), text, and its layer-1 rules |
| `policy_deps.yaml` | Which policies depend on which; loaded into `policy_deps` |
| `retention.yaml` | Retention days for transcripts, verdicts, and flagged calls; read by `purge` |

## data/
Output and fixtures, not code.
| Path | Purpose |
|---|---|
| `data/sample/` | Committed set of synthetic labeled calls used by the benchmark |
| `data/results/` | Local benchmark output; gitignored |
| `data/fixtures/` | Local replay fixtures recorded with `--record-fixtures`; gitignored |

## src/auditor/ (the pipeline)
| File | Purpose |
|---|---|
| `models.py` | Call, Turn, and Verdict shapes, plus enums for ledger states and verdict types |
| `db.py` | Schema creation and all SQL; the only file to change when moving to Postgres |
| `ledger.py` | State transitions (illegal ones rejected) and the reconciliation query |
| `ingest.py` | Idempotent intake: calls, transcripts, and a RECEIVED ledger row in one transaction |
| `asr_signals.py` | Per-segment quality signals, coverage %, and the AUDITABLE, PARTIAL, or UNAUDITABLE decision |
| `rules.py` | Layer-1 checks: clear pass, clear violation, or uncertain |
| `llm_client.py` | Real client, replay mock, and latency stub behind one interface |
| `funnel.py` | Sends uncertain segments and call-level checks to the LLM, verifies quoted evidence, merges results |
| `audit.py` | Worker loop: claim a call, run the pipeline, write verdicts and ledger state in one transaction |
| `resilience.py` | Backoff with jitter, circuit breaker, dead-letter queue, and the replayer |
| `reaudit.py` | Finds calls missing a verdict for the current policy version; dependency invalidation; dry-run |
| `review_queue.py` | Creates and queries human-review items |
| `purge.py` | Applies retention rules; supports `--dry-run` |
| `cli.py` | The commands behind the Makefile |

## src/synth/ (test-data generation)
| File | Purpose |
|---|---|
| `generator.py` | Seeded generator of synthetic collections calls with known labels |
| `inject.py` | Adds violations, noise, wrong-language gibberish, and prompt-injection phrases |

Kept out of `auditor/` so production code never imports test-data code.

## src/ui/ (web pages)
| File | Purpose |
|---|---|
| `app.py` | FastAPI routes; calls the same functions as the CLI |
| `templates/reaudit.html` | Choose policies, date range, and dependents; preview; run with progress |
| `templates/review.html` | Review queue table and call detail with evidence highlighted |

## tests/
| Folder | What it proves |
|---|---|
| `unit/` | Individual functions: rules, signals, ledger transitions, backoff math |
| `invariants/` | No call skipped, no duplicate verdicts, determinism, dependency re-audit scope, unauditable never "passed" |
| `adversarial/` | Prompt injection, gibberish, noise-masked audio, dependency cycles, 5% / 30% / 100% LLM failure |
| `load/` | 1k-call run in the test suite; 100k run via `make loadtest` |
| `ui/` | Page routes return correct data (kept minimal) |