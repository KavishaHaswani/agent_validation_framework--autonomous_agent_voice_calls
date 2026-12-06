"""Populate the auditor database.

    python -m auditor.seed --db auditor.db --reset \
        --call-logs data/raw/call_logs.csv --roster data/raw/agent_roster.csv \
        --logins data/raw/disposition_summary.csv --synthetic data/sample [--demo]

What goes in (always):
  policies / policy_deps  from config/*.yaml (cycle-checked)
  agents, agent_logins    from the roster and disposition_summary CSVs
  calls + ledger          from call_logs.csv (no transcripts exist for these, so ingest decides the
                          terminal state itself) and from the synthetic JSONL (ledger = RECEIVED,
                          the auditor will process them)
  verdicts, review_items  only the deterministic metadata policy (calling_hours) for CSV calls
  transcripts             synthetic calls only; ground-truth labels are NEVER stored in the DB

With --demo (for building the UI before the auditor exists; never use for metrics):
  synthetic_ground_truth verdicts, terminal ledger states, review items, sample review decisions
  and re-audit jobs for the dev split, all labelled as demo/oracle data.
"""
import argparse
import csv
import json
import sqlite3
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import yaml

from .db import connect, init_schema

CONNECTED = {"connected", "completed"}
NOT_CONNECTED = {"no_answer", "failed"}


# ------------------------------------------------------------------ helpers
def hhmm(s: str) -> str:
    h, m = s.strip().split(":")
    return f"{int(h):02d}:{int(m):02d}"


def minutes(s: str) -> int:
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def add_verdict(con, call_id, pid, ver, model, verdict, evidence, ts):
    con.execute("INSERT OR IGNORE INTO verdicts VALUES (?,?,?,?,?,?,?)", (call_id, pid, ver, model, verdict, evidence, ts))


def add_review(con, call_id, reason, ts):
    con.execute("INSERT OR IGNORE INTO review_items (call_id, reason, created_at) VALUES (?,?,?)", (call_id, reason, ts))


def set_ledger(con, call_id, state, reason, ts):
    con.execute("INSERT OR REPLACE INTO ledger VALUES (?,?,?,?)", (call_id, state, reason, ts))


# ------------------------------------------------------------------ policies
def load_policies(con, pol_path, dep_path, ts):
    cfg = yaml.safe_load(Path(pol_path).read_text())["policies"]
    for p in cfg:
        params_json = json.dumps(p["params"], sort_keys=True) if p.get("params") else None
        con.execute(
            "INSERT OR IGNORE INTO policies (policy_id, version, type, text, active_from, params_json) VALUES (?,?,?,?,?,?)",
            (p["id"], int(p["version"]), p["type"], " ".join(p["text"].split()), str(p["active_from"]), params_json),
        )
    deps = yaml.safe_load(Path(dep_path).read_text()).get("dependencies", [])
    graph = {}
    for d in deps:
        graph.setdefault(d["policy"], set()).update(d["depends_on"])
    known = {p["id"] for p in cfg}
    for a, bs in graph.items():
        assert a in known and bs <= known, f"unknown policy in dependency edge for {a}"

    def cyclic(node, stack):
        if node in stack:
            return True
        return any(cyclic(n, stack | {node}) for n in graph.get(node, ()))
    for a in graph:
        assert not cyclic(a, frozenset()), f"dependency cycle through {a}"
    for a, bs in graph.items():
        for b in sorted(bs):
            con.execute("INSERT OR IGNORE INTO policy_deps VALUES (?,?)", (a, b))
    current = {}
    for p in cfg:
        current[p["id"]] = max(current.get(p["id"], 0), int(p["version"]))
    hours = next((p for p in cfg if p["id"] == "calling_hours" and p.get("params")), None)
    window = (hhmm(hours["params"]["window_start"]), hhmm(hours["params"]["window_end"])) if hours else None
    return current, window


# ------------------------------------------------------------------ CSV data
def load_agents(con, roster, logins):
    n_a = n_l = 0
    with open(roster, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            con.execute("INSERT OR IGNORE INTO agents VALUES (?,?,?,?,?)", (r["agent_id"], r["users_first_name"],
                        r["users_last_name"], r["users_office_location"], r["org_id"])); n_a += 1
    with open(logins, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t = r["login_time"].strip()
            con.execute("INSERT OR IGNORE INTO agent_logins VALUES (?,?,?,?)", (r["agent_id"], r["org_id"], r["call_date"], hhmm(t) if t else None)); n_l += 1
    return n_a, n_l


def load_call_logs(con, path, window, current, unit, ts):
    stats = Counter()
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    # Deterministic order so the "first" record of a colliding ID is stable across runs.
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["created_ts"], i))
    seen = {}
    for i in order:
        r = rows[i]
        cid, payload = r["call_id"].strip(), tuple(r.values())
        conflict = False
        if cid in seen:
            if seen[cid][0] == payload:                       # identical re-delivery: idempotent skip
                stats["redelivered_identical_ignored"] += 1
                continue
            seen[cid][1] += 1                                 # same ID, different content: never drop silently
            cid, conflict = f"{cid}__dup{seen[cid][1]}", True
        else:
            seen[cid] = [payload, 1]
        stats["rows"] += 1
        try:
            start = datetime.fromisoformat(r["created_ts"])
            dur = float(r["duration"])
            assert dur >= 0
            end = start + timedelta(minutes=dur) if unit == "minutes" else start + timedelta(seconds=dur)
            err = None
        except (ValueError, AssertionError):
            start = end = None
            err = "BAD_TIMESTAMP_OR_DURATION"
        status = r["status"].strip()
        con.execute("INSERT INTO calls (call_id, started_at, ended_at, telephony_disposition, agent_id, org_id, installment_id, source) "
                    "VALUES (?,?,?,?,?,?,?, 'csv')",
                    (cid, start.isoformat() if start else None, end.isoformat() if end else None, status,
                     r["agent_id"], r["org_id"], r["installment_id"]))
        if err or conflict or status not in CONNECTED | NOT_CONNECTED:
            reason = err or ("DUPLICATE_ID_CONFLICT" if conflict else "UNKNOWN_STATUS")
            set_ledger(con, cid, "FAILED", reason, ts); stats["failed:" + reason] += 1
            continue
        if window and "calling_hours" in current:                 # deterministic metadata policy
            m = start.hour * 60 + start.minute
            bad = not minutes(window[0]) <= m < minutes(window[1])
            add_verdict(con, cid, "calling_hours", current["calling_hours"], "rule-engine",
                        "VIOLATION" if bad else "PASS",
                        f"call started {start.strftime('%H:%M')}; allowed {window[0]}-{window[1]}", ts)
            if bad:
                add_review(con, cid, "VIOLATION:calling_hours", ts); stats["calling_hours_violations"] += 1
        if status in CONNECTED:
            set_ledger(con, cid, "PARTIAL", "NO_TRANSCRIPT_METADATA_ONLY", ts); stats["partial_no_transcript"] += 1
        else:
            set_ledger(con, cid, "UNAUDITABLE", "NO_CONTENT_NOT_CONNECTED", ts); stats["unauditable_not_connected"] += 1
    return stats


def login_anomalies(con):
    """Findings only (not stored): calls placed before the agent's logged-in time, or by agents with no login."""
    before = con.execute("""SELECT COUNT(*) FROM calls c JOIN agent_logins l ON l.agent_id=c.agent_id AND l.call_date=substr(c.started_at,1,10)
                            WHERE l.login_time IS NOT NULL AND substr(c.started_at,12,5) < l.login_time""").fetchone()[0]
    nologin = con.execute("""SELECT COUNT(*) FROM calls c JOIN agent_logins l ON l.agent_id=c.agent_id AND l.call_date=substr(c.started_at,1,10)
                             WHERE l.login_time IS NULL""").fetchone()[0]
    return before, nologin


# ------------------------------------------------------------------ synthetic JSONL
def validate_record(rec):
    """Ingest-stage validation. Returns an error code or None."""
    md, turns = rec.get("metadata") or {}, rec.get("turns")
    if not md.get("started_at"):
        return "VALIDATION:missing_started_at"
    if not isinstance(turns, list):
        return "VALIDATION:missing_turns"
    prev = 0.0
    for t in turns:
        if t.get("speaker") not in ("agent", "borrower"):
            return "VALIDATION:unknown_speaker"
        if not t["start"] < t["end"]:
            return "VALIDATION:end_before_start"
        if t["start"] < prev:
            return "VALIDATION:out_of_order"
        prev = t["end"]
    return None


def ingest_record(con, rec, source, ts):
    """Idempotent: re-delivery of the same call_id changes nothing. Returns 'new' | 'redelivery'."""
    cid, md = rec["call_id"], rec.get("metadata") or {}
    cur = con.execute("INSERT OR IGNORE INTO calls VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (cid, md.get("campaign_id"), md.get("bot_version"), md.get("started_at"), md.get("ended_at"), md.get("language"),
                       md.get("due_date"), md.get("disposition"), md.get("recording_url"), None, None, None, source))
    if cur.rowcount == 0:
        return "redelivery"
    err = validate_record(rec)
    if err:
        set_ledger(con, cid, "FAILED", err, ts)
    elif not rec["turns"]:
        set_ledger(con, cid, "UNAUDITABLE", "NO_CONTENT", ts)
    else:
        con.execute("INSERT INTO transcripts VALUES (?,?,?)", (cid, json.dumps(rec["turns"], ensure_ascii=False), ts))
        set_ledger(con, cid, "RECEIVED", None, ts)
    return "new"


def load_synthetic(con, folder, ts):
    folder, recs, stats = Path(folder), {}, Counter()
    for name in ("dev", "test", "edge_inputs"):
        p = folder / f"{name}.jsonl"
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            recs[rec["call_id"]] = (rec, name)
            stats[f"{name}:{ingest_record(con, rec, 'synthetic', ts)}"] += 1
    rd = folder / "redeliveries.json"
    if rd.exists():                                              # replay: must be a no-op
        for ids in json.loads(rd.read_text()).values():
            for cid in ids:
                if cid in recs:
                    stats["redelivery_replayed:" + ingest_record(con, recs[cid][0], "synthetic", ts)] += 1
    return recs, stats


# ------------------------------------------------------------------ demo rows
def seed_demo(con, recs, current, ts):
    """Oracle data for UI development. Everything is labelled so it can't be mistaken for real results."""
    n_v = n_i = 0
    for cid, (rec, split) in recs.items():
        if split != "dev" or "labels" not in rec:
            continue
        lb = rec["labels"]
        term = lb["expected_terminal"]
        if term.startswith("UNAUDITABLE_"):
            set_ledger(con, cid, "UNAUDITABLE", term.split("_", 1)[1], ts)
        elif term in ("AUDITED", "PARTIAL"):
            set_ledger(con, cid, term, None if term == "AUDITED" else "PARTIAL_COVERAGE", ts)
            viol = {v["policy_id"]: v for v in lb["violations"]}
            for pid, ver in current.items():
                if pid in viol:
                    add_verdict(con, cid, pid, ver, "synthetic_ground_truth", "VIOLATION", viol[pid].get("evidence") or viol[pid].get("note"), ts)
                elif pid in lb["unprovable"]:
                    add_verdict(con, cid, pid, ver, "synthetic_ground_truth", "UNPROVABLE", "required disclosure turn unreadable", ts)
                else:
                    add_verdict(con, cid, pid, ver, "synthetic_ground_truth", "PASS", None, ts)
                n_v += 1
        if lb["expected_review"]:
            add_review(con, cid, "+".join(lb["review_reasons"]), ts); n_i += 1
    items = con.execute("""SELECT i.item_id, i.call_id FROM review_items i JOIN calls c USING(call_id)
                           WHERE c.source='synthetic' ORDER BY i.item_id LIMIT 12""").fetchall()
    for item_id, cid in items:
        lb = recs[cid][0]["labels"]
        dec = "CONFIRM_VIOLATION" if lb["violations"] else "ESCALATE"
        con.execute("INSERT INTO review_decisions (item_id, reviewer, decision, note, decided_at) VALUES (?,?,?,?,?)",
                    (item_id, "demo_seed", dec, "demo row derived from synthetic ground truth", ts))
        con.execute("UPDATE review_items SET status='DECIDED' WHERE item_id=?", (item_id,))
    total = con.execute("SELECT COUNT(*) FROM calls WHERE source='synthetic'").fetchone()[0]
    con.execute("INSERT INTO reaudit_jobs (params_json, status, done, total) VALUES (?,?,?,?)",
                (json.dumps({"policies": ["no_false_promises"], "include_dependents": True, "since": "2026-11-01", "until": "2026-11-30", "demo": True}),
                 "DONE", total, total))
    con.execute("INSERT INTO reaudit_jobs (params_json, status, done, total) VALUES (?,?,?,?)",
                (json.dumps({"policies": ["pii_leak"], "include_dependents": False, "demo": True}), "QUEUED", 0, total))
    return n_v, n_i, len(items)


# ------------------------------------------------------------------ checks & report
def integrity(con):
    q = lambda s: con.execute(s).fetchone()[0]
    issues = {
        "foreign_key_violations": len(con.execute("PRAGMA foreign_key_check").fetchall()),
        "calls_without_ledger_row": q("SELECT COUNT(*) FROM calls c LEFT JOIN ledger l USING(call_id) WHERE l.call_id IS NULL"),
        "ledger_without_call": q("SELECT COUNT(*) FROM ledger l LEFT JOIN calls c USING(call_id) WHERE c.call_id IS NULL"),
        "labels_leaked_into_transcripts": q("SELECT COUNT(*) FROM transcripts WHERE turns_json LIKE '%expected_terminal%'"),
    }
    return issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="auditor.db")
    ap.add_argument("--reset", action="store_true", help="delete the database file first")
    ap.add_argument("--policies", default="config/policies.yaml")
    ap.add_argument("--deps", default="config/policy_deps.yaml")
    ap.add_argument("--call-logs"); ap.add_argument("--roster"); ap.add_argument("--logins")
    ap.add_argument("--synthetic", help="folder with dev.jsonl, test.jsonl, edge_inputs.jsonl, redeliveries.json")
    ap.add_argument("--duration-unit", choices=["minutes", "seconds"], default="minutes",
                    help="unit of call_logs.duration (assumed; the CSV does not say)")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--as-of", help="timestamp stored in created_at/updated_at (default: now)")
    a = ap.parse_args()
    if a.reset and Path(a.db).exists():
        Path(a.db).unlink()
        for ext in ("-wal", "-shm"):
            Path(a.db + ext).unlink(missing_ok=True)
    ts = a.as_of or datetime.now().replace(microsecond=0).isoformat()
    con = connect(a.db)
    init_schema(con)
    if con.execute("SELECT COUNT(*) FROM calls").fetchone()[0]:
        raise SystemExit(f"{a.db} already has data; rerun with --reset to rebuild it (seeding is not incremental)")
    with con:
        current, window = load_policies(con, a.policies, a.deps, ts)
        print(f"policies: {len(current)} loaded; calling_hours window = {window}")
        if a.roster and a.logins:
            print("agents / logins:", load_agents(con, a.roster, a.logins))
        if a.call_logs:
            st = load_call_logs(con, a.call_logs, window, current, a.duration_unit, ts)
            print("call_logs.csv:", dict(st))
        recs = {}
        if a.synthetic:
            recs, st = load_synthetic(con, a.synthetic, ts)
            print("synthetic:", dict(st))
        if a.demo:
            print("demo rows (verdicts, review items, decisions):", seed_demo(con, recs, current, ts))
    print("\nrow counts:")
    for t in ("calls", "transcripts", "ledger", "policies", "policy_deps", "verdicts", "review_items", "review_decisions", "reaudit_jobs", "agents", "agent_logins"):
        print(f"  {t:17s}{con.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]:>6}")
    print("\nledger states:", dict(con.execute("SELECT state||COALESCE(':'||reason,''), COUNT(*) FROM ledger GROUP BY 1").fetchall()))
    if a.call_logs and a.roster:
        print("login anomalies (calls before login, calls by agents with no login):", login_anomalies(con))
    print("integrity:", integrity(con))


if __name__ == "__main__":
    main()
