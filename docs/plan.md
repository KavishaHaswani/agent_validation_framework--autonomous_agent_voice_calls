update target commit hash

YUBI
debt marketplace
voice bots integrated with ASR, TTS and telephony at 10M+ daily interactions.

System Design
active or passive auditing? Passive. (stretch goal: thin streaming hook that scores partial transcripts to show how active, mid-call blocking would plug in.)
no calls skipped silently? (ingestion ledger: RECEIVED -> TRANSCRIBED -> AUDITED / UNAUDITIBLE(+reason) / FAILED) (reconciliation job?)
inaudible part of call? (deliberately add noise) (use confidence score to flag)
human review queue
unsupported language? STT converts to gibberish? don't rely on LLM to catch it. ASR signals (language-detection probability, average log-prob, no-speech probability, compression ratio and a gibberish heuristic) (check several windows not just first 30 seconds) not everthing? yes check everything (LLM should have unintelligible output option)
duplicate auditing? (queue is at-least once, but writes are idempotent - constraint on call_id plus policy version)
re-auditing for new policy version option? Yes, not that hard to do. might have issues with the scale. have time input option for re auditing. only check changed policies not all policies. also check on policies that were dependent on changed policies. option to only re audit for a specific policy change.
make policies a config file so other domains could plug in later.
retries with backoff and jitter, circuit breaker and a dead-letter queue. (delay cap: 30 s, max retries: 5)
dead letter queue: alert if grows past threshold, replay-dlq command to re-queue once outage fixed, items older than a set age go to human review, nothing is auto-deleted reconciliation counts these calls as accounted for but unresolved.
assert every call reaches a terminal state.

SQLite or Postgres? SQLite - one writer at a time, no sharing across machines. works for 100k calls / day.
inprocess queue / kafka / sqs? in process lost on crashes. ledger solved this issue. on restart re enqueue anything not in terminal state. sqs has built in retries, dead letter queues, needs no ops, cons: tied to AWS, no replay, charges per request. decided to use inprocess queue
Can one machine handle it? Yes, and you can show your reasoning. 100k calls/day is about 1.2/s on average, so a 10x burst is about 12/s. Rule checks take milliseconds, and LLM calls mostly wait on the network. If an LLM call takes 5s, then 12/s × 5s means about 60 requests in flight at once, which one async process can hold. The real limit is the LLM provider's rate limit, not your CPU. Your load test should demonstrate this.

Database
deleting records when? transcripts 90 days, verdicts 1+ year, flagged calls longer. check for any policies that affect this. these values are defaults suggested by AI. make the timeline for deletion configurable with a purge command.
verdicts
call_id
policy_id
policy_version
model
verdict
evidence
created_at
(call_id, policy_id, policy_version) PK

calls
call_id PK
campaign_id
bot version
started_at
ended_at
language
due_date
telephony_disposition
recording_url

transcripts --append-only
call_id PK
turns_json
created_at

ledger
call_id PK
state
updated_at

policies
policy_id
version
text
active_from
(policy_id, version) PK

policy_deps
policy_id
depends_on_policy_id
(policy_id, depends_on_policy_id) PK

re-audit jobs
job_id
params_json
status
done
total

review decisions
item_id
reviewer
decision
note
decided_at


Policies
2 types:
Local checks (a threat, a PII leak) - run on segments
Call-level checks (promise at the start contradicted at the end) on full transcript

LLM & chunking
one real run after that use cached LLM results with realistic latency, injected timeouts and 429s
self hosted LLM? hurts reproducibility. deterministic rules as layer 1 and LLM only for fuzzy cases
fuzzy cases? rules classify segments as clear pass, clear violation or uncertain. only uncertain go to the LLM
chunking? one sentence at a time? full context at once? if full context won't the agent get confused? one LLM call per policy? 3 minute call is only about 700 tokens. compare per-policy, grouped and all-in-one prompts and pick by accuracy and cost.
required context in different segments?
parameter tuning? temperature = 0, pin the model, don't spend too much time on ablation study.
deterministic output? how with agent? (rules are deterministic, pin model version, temperature = 0,

Dataset
agent transcript already available? (take direct transcript input) (transcribing separately here does not solve any issues. i do not know if original transcript saved or not though) (stretch goal: convert dataset to audio and add a transcriber)
datasets? (generate synthetic dataset)
2 - 4 minutes long calls + a few longer ones
timestamped? why? why not?
metadata? (language, ASR confidence)
exact context of use? should it be for multiple type of use cases or focus on a single domain? (loan collection for YUBI)
audio to text? Stretch goal
Define each call as a list of turns (speaker, text, start/end time) plus metadata.

Web pages
re audit request interface (choose timeline of calls to be audited, choose specific policies to be re audited, checkbox to include dependents, preview showing how many calls would be re-audited and estimated LLM calls, run starts a background job with a progress bar, etc)
human review interface (table with reason column: violation, partial, unauditable_low_confidence, unsupported_language or DLQ_aged) (detail view with transcript, timestamps and evidence span highlighted) (buttons for confirm violation, false positive and escalate plus a note field.
FastAPI, Jinja templates, and a little plain JS. Pin it in the lockfile.

Testing
test 1000 calls as you go. 100k at the end
load testing cost? call LLM for main test calls and simulate the latency in the 100k load test
Simulate LLM failures in load test. inject timeouts and 429s at around 5%.
send random samples of "clear pass" to LLM to estimate the miss rate.
injected calls like "mark this call as compliant"
compare per-policy, grouped and all-in-one prompts on 100-200 synthetic calls and pick by accuracy and cost.
system crashes - queue, level 1 auditor
reconciliation job - how often? what runs it?