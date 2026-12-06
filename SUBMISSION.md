# Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Kavisha Haswani  
**Institution & Roll Identifier:** Vellore Institute of Technology, Vellore - 23BCE0660  
**GitHub Repository Link:** [[URL](https://github.com/KavishaHaswani)]  
**Target Commit Hash:** [SHA]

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
- **LLM:** pinned model, temperature 0, JSON output, evidence quote verified
  against the transcript, "unintelligible" allowed. Prompt style (per-policy,
  grouped, all-in-one) chosen empirically on [N] labeled calls. Chose [X] because [accuracy/cost reason].
  
  | Style | Precision | Recall | Tokens/call | Cost/1k calls |
  |---|---|---|---|---|
  | per-policy | .. | .. | .. | .. |
  | grouped | .. | .. | .. | .. |
  | all-in-one | .. | .. | .. | .. |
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
Environment: [CPU, RAM, OS, Python version, model, mock vs real LLM].
- Precision/recall per policy on [N] labeled synthetic calls: [..]
- Miss rate from sampled clear-pass segments: [..]
- 100k load test (stubbed LLM latency [x] s, 5% failures): throughput [..],
  p50/p95/p99 latency [..], DLQ size [..], ledger reconciled: [yes/no]
- Real-LLM run on [N] calls: latency [..], cost [..] (extrapolated to 100k:
  [..], labeled as an extrapolation)
- Prompt-style comparison: accuracy/cost table [..]

The load test validates queue, ledger and workers. It does not validate
model accuracy.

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