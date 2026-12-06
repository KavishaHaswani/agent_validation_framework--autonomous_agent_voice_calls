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
  params_json TEXT,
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
  latency_ms     REAL,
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
CREATE TABLE IF NOT EXISTS dlq_items (
  call_id         TEXT PRIMARY KEY REFERENCES calls(call_id),
  attempt_count   INTEGER NOT NULL DEFAULT 0,
  replay_count    INTEGER NOT NULL DEFAULT 0,
  first_failed_at TEXT NOT NULL,
  last_failed_at  TEXT NOT NULL,
  last_error      TEXT,
  next_retry_at   TEXT,
  status          TEXT NOT NULL DEFAULT 'PENDING' CHECK (status IN ('PENDING','AGED_REVIEW','RECOVERED'))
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
CREATE INDEX IF NOT EXISTS idx_dlq_status      ON dlq_items(status);

CREATE TABLE IF NOT EXISTS llm_cache (
  key             TEXT PRIMARY KEY,
  call_id         TEXT,
  model           TEXT,
  prompt_style    TEXT,
  prompt_sha256   TEXT,
  policy_ids_json TEXT,
  versions_json   TEXT,
  response_json   TEXT NOT NULL,
  input_tokens    INTEGER NOT NULL DEFAULT 0,
  output_tokens   INTEGER NOT NULL DEFAULT 0,
  latency_ms      REAL NOT NULL DEFAULT 0,
  hit_count       INTEGER NOT NULL DEFAULT 0,
  created_at      TEXT NOT NULL,
  last_used_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS llm_calls (
  id             INTEGER PRIMARY KEY AUTOINCREMENT,
  key            TEXT,
  call_id        TEXT,
  model          TEXT,
  prompt_style   TEXT,
  scope          TEXT,
  input_tokens   INTEGER NOT NULL DEFAULT 0,
  output_tokens  INTEGER NOT NULL DEFAULT 0,
  latency_ms     REAL NOT NULL DEFAULT 0,
  cached         INTEGER NOT NULL DEFAULT 0,
  error          TEXT,
  created_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_llm_calls_model   ON llm_calls(model);
CREATE INDEX IF NOT EXISTS idx_llm_calls_created ON llm_calls(created_at);
CREATE INDEX IF NOT EXISTS idx_llm_cache_call    ON llm_cache(call_id);
"""


def connect(path: str, timeout: float = 30.0) -> sqlite3.Connection:
    """Open a SQLite connection configured for WAL mode and concurrent readers/writers."""
    con = sqlite3.connect(path, timeout=timeout)
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA journal_mode = WAL")
    con.execute("PRAGMA busy_timeout = 10000")
    con.execute("PRAGMA synchronous = NORMAL")
    return con


def _ensure_column(con: sqlite3.Connection, table: str, column: str, ddl_type: str) -> None:
    cols = {row[1] for row in con.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        con.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl_type}")


def init_schema(con: sqlite3.Connection) -> None:
    """Create tables and indexes if missing, and apply idempotent column migrations."""
    con.executescript(SCHEMA)
    _ensure_column(con, "policies", "params_json", "TEXT")
    _ensure_column(con, "verdicts", "latency_ms", "REAL")
