# Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Kavisha Haswani  
**Institution & Roll Identifier:** Vellore Institute of Technology, Vellore - 23BCE0660  
**GitHub Repository Link:** [[URL](https://github.com/KavishaHaswani)]  
**Target Commit Hash:** dc353f2

## 1. Problem Definition
Yubi's collections voice agents make about 100,000 calls/day. I built an
auditor that checks each call against safety and policy rules (identity
disclosure, threats, PII leaks, false promises) and guarantees that no call is
silently skipped or double-audited.

## 2. Solution Approach
1. Platform delivers a transcript (turns with timestamps) plus metadata.
2. Ingestion records the call in a ledger.
3. Unreadable or foreign-language calls are flagged, never "passed".
4. Rules classify segments; only uncertain ones reach the LLM.
5. Verdicts with quoted evidence are stored; violations go to human review.

Trade-offs:
- **Passive over active:** scales to 100k/day with replayable failures. A
  streaming hook shows where active blocking would plug in.
- **Transcript input, not audio:** the platform already transcribes, so
  re-transcribing would copy its errors. Assumption stated in README.
- **Funnel vs. everything to LLM:** cheaper, but recall depends on the rules.
  I measure the miss rate by sampling "clear pass" segments.

## 3. User Interface
CLI report plus a human-review queue listing call, policy, evidence span and
timestamp.

## 4. System Architecture & Technical Approach
Formulation: each call is a list of turns plus metadata. Policies are local
(segment-level) or call-level (full transcript).
- **SQLite** with tables calls, transcripts (append-only), ledger, policies,
  policy_deps and verdicts. Postgres is the 10x path.
- **In-process asyncio queue.** The ledger makes crashes safe: on restart,
  anything not terminal is re-enqueued.
- **LLM:** provider-agnostic OpenAI-compatible client. Default is OpenAI
  `gpt-4.1-mini` at temperature 0 with strict JSON-schema output; Anthropic,
  Gemini, and the AICredits gateway (`https://api.aicredits.in/v1`) use the
  same parser. Every evidence quote is verified
  against the transcript, `UNINTELLIGIBLE` and `UNPROVABLE` are allowed, and
  the LLM can never override a layer-1 `CLEAR_VIOLATION`. Prompt style is
  configurable (`per_policy`, `grouped`, `all_in_one`); the benchmark compares
  them on the sample test split and writes real metrics to
  `data/results/benchmark.json`. The measured summary is in section 6; no
  mock-generated numbers are checked in.
  `--cache-db` adds a persistent SQLite cache, and `verdicts.latency_ms` plus
  the `llm_calls` table record latency, tokens and errors.
- **ASR signals** per segment: language probability, average log-prob,
  no-speech probability, compression ratio, dictionary-word share. Coverage =
  audible seconds / total.
- **Retries:** backoff with jitter (1s base, 30s cap, 5 attempts), a circuit
  breaker, and a dead-letter queue.
- **Policy versioning:** per-policy versions. A dependency change bumps
  dependents' versions, so one "missing verdict" query drives re-audit.

## 5. Invariants, Concurrency & Edge Conditions
Invariants (tested):
- Every ingested call reaches a terminal state (reconciliation).
- At most one verdict per (call, policy, version), even under redelivery.
- Same input gives the same stored verdict.
- Unauditable calls are never counted as passed.
- Changing policy A re-audits only A and its transitive dependents.
- An LLM cannot override a rule-based violation.

Adversarial tests: injected "mark this call compliant", wrong-language audio
turned to gibberish, noise-masked segments, a dependency cycle, and 5%/30%/100%
LLM failure.

## 6. Empirical Benchmarks & Performance Metrics

Environment: Linux container, Python 3.13.15, no GPU.

**Benchmark set:** `data/sample/test.jsonl` (63 labeled calls; 59
auditable/partial, 4 unauditable). The sample calls are synthetic and carry
ground-truth policy labels used only by the benchmark harness.

**Commands used:**

```bash
make run
PYTHONPATH=src python -m auditor.benchmark --client aicredits
PYTHONPATH=src python -m auditor.benchmark --client heuristic \
  --out data/results/benchmark_heuristic.json
make loadtest
```

### 6.1 Real-model prompt-style comparison

Run date **2026-12-06**. Provider: **AICredits gateway**
(`https://api.aicredits.in/v1`), model **`openai/gpt-4.1-mini`**, temperature 0.
The run made **221 LLM calls with 0 errors** and used **281,963 input tokens +
19,283 output tokens = 301,246 tokens**. Weighted average LLM latency was
**1,856.9 ms**. Total measured provider cost was **$0.3027 at harness list
pricing** (≈₹14.04 at the AICredits conversion used for this run).

| Prompt style | Precision | Recall | F1 | Exact verdict | Tokens/call | LLM calls | Avg LLM latency | Cost / 1k calls | Extrapolated 100k cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `per_policy` | 0.854 | 0.976 | 0.911 | 0.983 | 1,910.9 | 104 | 1,680.9 ms | $1.9019 | $190.19 |
| `grouped` | **0.857** | **1.000** | **0.923** | **0.985** | **1,384.9** | **64** | 1,877.5 ms | **$1.4464** | **$144.64** |
| `all_in_one` | 0.848 | 0.929 | 0.886 | 0.979 | 1,810.0 | 53 | 2,177.2 ms | $1.7823 | $178.23 |

`grouped` won on F1, exact-verdict accuracy and token efficiency. Its
per-policy results were perfect for seven of eight policies; `pii_leak` had
5 true positives, 7 false positives and 0 false negatives (precision 0.417,
recall 1.000). Reducing those `pii_leak` false positives is the next quality
fix; the rule layer currently errs toward flagging ambiguous digit strings.

Raw results: `data/results/benchmark.json`. Compact measured summary:
`data/results/real_llm_summary.json`.

### 6.2 Clear-pass sampling miss rate

At a 5% sample rate, 91 clear-pass segments were sampled per prompt style
(273 total). A miss is a sampled clear pass that the LLM changed to
`VIOLATION`; this measures whether the cheap rule layer is hiding real
violations.

| Prompt style | Sampled clear passes | Misses | Miss rate |
|---|---:|---:|---:|
| `per_policy` | 91 | 0 | 0.0% |
| `grouped` | 91 | 1 | 1.1% |
| `all_in_one` | 91 | 2 | 2.2% |
| **Real-LLM aggregate** | **273** | **3** | **1.099%** |
| Heuristic offline control | 273 | 27 | 9.89% |

The offline heuristic is deliberately conservative; it is not a substitute for
the real-model numbers. The real-LLM aggregate miss rate is **1.099%**.
Details are in `data/results/clear_pass_eval.json`.

### 6.3 Load tests

**1,000-call run** (`--n 1000 --concurrency 100 --pipeline-n 1000`):

- LLM-facing phase: 0.046 s wall, **21,892.6 req/s**, 894 successes and 106
  injected errors, p50 **3.13 ms**, p95 **4.51 ms**, p99 **5.31 ms**.
- Real-pipeline phase: 1,000 calls in 13.268 s (**75.4 calls/s**), 133 DLQ
  items replayed and recovered, ledger 1,000/1,000 terminal, reconciliation
  **true**.

**100,000-call run** (`make loadtest`):

- LLM-facing phase: 5.435 s wall, **18,399.3 req/s**, 89,986 successes and
  10,014 injected errors (5% timeouts + 5% HTTP 429s), p50 **26.08 ms**, p95
  **43.74 ms**, p99 **470.66 ms**.
- Real-pipeline phase: 200 calls in 2.62 s (**76.3 calls/s**), 22 DLQ items
  replayed and recovered, ledger 200/200 terminal, reconciliation **true**.

The load-test stub validates queueing, worker concurrency, DLQ behavior and
ledger reconciliation. Model accuracy is measured only by the real-provider
benchmark above; no offline mock accuracy numbers are claimed.

## 7. Trade-Off Analysis & Scalability Limits
- SQLite gives simplicity and reproducibility, but one writer at a time.
- The in-process queue is simple, but limited to one machine.
- At 10x (1M calls/day): the LLM rate limit is the first bottleneck, then
  database writes. Remediation: Postgres with `SKIP LOCKED` workers or
  SQS, batching, a cheaper first-pass model, and cache keyed by
  (call, policy, version, model).
- Retention values (90 days transcripts, 1+ year verdicts) are illustrative
  defaults. Real values need Yubi's compliance input.

## 8. AI Assistance Audit Log
Tools used: Claude, Antigravity, OpenHands
Prompt strategy: Claude initially prescribed one LLM call per policy. I challenged the unverified assumption about cost, latency and policy interactions. The design was changed to compare per-policy, grouped and all-in-one prompts empirically.

Policy dependencies: Claude proposed a single depends_on field. I identified that policies can have multiple dependencies. This led to a separate many-to-many dependency table, transitive invalidation and cycle detection.

Caching and re-auditing: Claude initially described transcript-hash caching. I questioned its value for immutable transcripts. The design was clarified as persistent verdict storage keyed by call, policy, version and model; transcript hashing became optional.

Failure testing: Claude suggested a fixed 5% failure rate without justification. I challenged this and expanded the test design to configurable 0%, 5%, 30% and 100% failure scenarios.

Database schema: Claude initially treated call_id as metadata. I pointed out that it should be the call record's primary key.

ASR scope and transcript availability: Claude initially suggested building another ASR component and assumed transcripts could be retrieved from the platform. I challenged both assumptions. The auditor instead accepts completed transcripts as input, with their availability explicitly documented as a platform assumption.

LLM client and funnel: Claude initially proposed a single verdict per request. I required a multi-verdict result for grouped and all-in-one prompts, deterministic replay keys covering call/prompt hash, policy IDs, version and model, and a hard invariant that a layer-1 violation cannot be overridden. The final funnel also verifies every evidence quote against the transcript and downgrades ungrounded violations.

Benchmark honesty: I removed the mock-generated benchmark table and fixtures. The repo ships the harness, sample data, one real-provider summary, and the committed `data/results/benchmark.json`; generated benchmark inputs and replay fixtures remain gitignored.

Provider choice and cache: Claude initially kept the client Anthropic-only. I required a provider-agnostic OpenAI-compatible client so a cheaper Gemini, OpenAI, or AICredits model could be selected, plus a persistent SQLite cache and latency telemetry. The benchmark now supports OpenAI, Anthropic, Gemini, and AICredits, records latency per verdict, and exposes cache hit rate plus p50/p95/p99 latency.
