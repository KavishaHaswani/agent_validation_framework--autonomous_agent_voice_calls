"""All SQL schema lives here; this is the only module to change when moving SQLite -> Postgres."""
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
  call_id               TEXT PRIMARY KEY,
  campaign_id           TEXT,
  bot_version           TEXT,
  started_at            TEXT,              -- ISO-8601, local time; NULL only for records that failed validation
  ended_at              TEXT,
  language              TEXT,
  due_date              TEXT,
  telephony_disposition TEXT,
  recording_url         TEXT,
  agent_id              TEXT,              -- extra: present in the Yubi CSV export
  org_id                TEXT,              -- extra
  installment_id        TEXT,              -- extra
  source                TEXT NOT NULL      -- 'csv' | 'synthetic'
);
CREATE TABLE IF NOT EXISTS transcripts (   -- append-only: updates are blocked by trigger
  call_id    TEXT PRIMARY KEY REFERENCES calls(call_id),
  turns_json TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS transcripts_no_update BEFORE UPDATE ON transcripts
BEGIN SELECT RAISE(ABORT, 'transcripts are append-only'); END;
CREATE TABLE IF NOT EXISTS ledger (
  call_id    TEXT PRIMARY KEY REFERENCES calls(call_id),
  state      TEXT NOT NULL CHECK (state IN ('RECEIVED','TRANSCRIBED','AUDITED','PARTIAL','UNAUDITABLE','FAILED')),
  reason     TEXT,                         -- extra: why UNAUDITABLE / FAILED / PARTIAL
  updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS policies (
  policy_id   TEXT NOT NULL,
  version     INTEGER NOT NULL,
  type        TEXT NOT NULL CHECK (type IN ('local','call','metadata')),   -- extra
  text        TEXT NOT NULL,
  active_from TEXT NOT NULL,
  PRIMARY KEY (policy_id, version)
);
CREATE TABLE IF NOT EXISTS policy_deps (
  policy_id            TEXT NOT NULL,
  depends_on_policy_id TEXT NOT NULL,
  PRIMARY KEY (policy_id, depends_on_policy_id),
  CHECK (policy_id <> depends_on_policy_id)
);
CREATE TABLE IF NOT EXISTS verdicts (
  call_id        TEXT NOT NULL REFERENCES calls(call_id),
  policy_id      TEXT NOT NULL,
  policy_version INTEGER NOT NULL,
  model          TEXT NOT NULL,            -- 'rule-engine', an LLM id, or 'synthetic_ground_truth' (demo only)
  verdict        TEXT NOT NULL CHECK (verdict IN ('PASS','VIOLATION','UNPROVABLE','UNINTELLIGIBLE')),
  evidence       TEXT,
  created_at     TEXT NOT NULL,
  PRIMARY KEY (call_id, policy_id, policy_version),
  FOREIGN KEY (policy_id, policy_version) REFERENCES policies(policy_id, version)
);
CREATE TABLE IF NOT EXISTS review_items (  -- extra: review_decisions.item_id points here
  item_id    INTEGER PRIMARY KEY AUTOINCREMENT,
  call_id    TEXT NOT NULL REFERENCES calls(call_id),
  reason     TEXT NOT NULL,
  status     TEXT NOT NULL DEFAULT 'OPEN' CHECK (status IN ('OPEN','DECIDED')),
  created_at TEXT NOT NULL,
  UNIQUE (call_id, reason)
);
CREATE TABLE IF NOT EXISTS review_decisions (
  decision_id INTEGER PRIMARY KEY AUTOINCREMENT,   -- extra: an item may get several decisions
  item_id     INTEGER NOT NULL REFERENCES review_items(item_id),
  reviewer    TEXT NOT NULL,
  decision    TEXT NOT NULL CHECK (decision IN ('CONFIRM_VIOLATION','FALSE_POSITIVE','ESCALATE')),
  note        TEXT,
  decided_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reaudit_jobs (
  job_id      INTEGER PRIMARY KEY AUTOINCREMENT,
  params_json TEXT NOT NULL,
  status      TEXT NOT NULL CHECK (status IN ('QUEUED','RUNNING','DONE','FAILED')),
  done        INTEGER NOT NULL DEFAULT 0,
  total       INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS agents (          -- extra: from agent_roster.csv
  agent_id TEXT PRIMARY KEY, first_name TEXT, last_name TEXT, office_location TEXT, org_id TEXT
);
CREATE TABLE IF NOT EXISTS agent_logins (    -- extra: from disposition_summary.csv
  agent_id TEXT NOT NULL REFERENCES agents(agent_id), org_id TEXT, call_date TEXT NOT NULL, login_time TEXT,
  PRIMARY KEY (agent_id, call_date)
);
CREATE INDEX IF NOT EXISTS idx_ledger_state    ON ledger(state);
CREATE INDEX IF NOT EXISTS idx_calls_started   ON calls(started_at);
CREATE INDEX IF NOT EXISTS idx_verdicts_policy ON verdicts(policy_id, policy_version);
"""


def connect(path: str) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA journal_mode = WAL")
    return con


def init_schema(con: sqlite3.Connection) -> None:
    con.executescript(SCHEMA)
