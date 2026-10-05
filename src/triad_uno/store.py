"""SQLite persistence for teams, submissions, jobs, schedules, results.

PostgreSQL is the production target per the plan; this module keeps the
same record shapes with a portable SQLite backend (WAL mode) so local
dev, CI, and the single-host event run without extra services. All
writes use explicit transactions; results have a PK on game_id so
duplicate completions cannot double-count.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import time
from pathlib import Path
from typing import Any

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS teams (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  token_hash TEXT NOT NULL UNIQUE,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS submission_versions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  team_id TEXT NOT NULL REFERENCES teams(id),
  version_no INTEGER NOT NULL,
  state TEXT NOT NULL,
  manifest TEXT NOT NULL DEFAULT '{}',
  archive_path TEXT NOT NULL DEFAULT '',
  digest TEXT NOT NULL DEFAULT '',
  report TEXT NOT NULL DEFAULT '{}',
  created_at REAL NOT NULL,
  UNIQUE(team_id, version_no)
);
CREATE TABLE IF NOT EXISTS final_designations (
  team_id TEXT PRIMARY KEY REFERENCES teams(id),
  version_id INTEGER NOT NULL REFERENCES submission_versions(id),
  designated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS eval_manifests (
  id TEXT PRIMARY KEY,
  config TEXT NOT NULL,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS scheduled_games (
  id TEXT PRIMARY KEY,
  eval_id TEXT NOT NULL REFERENCES eval_manifests(id),
  game_no INTEGER NOT NULL,
  block_id TEXT NOT NULL,
  seed INTEGER NOT NULL,
  seats TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'scheduled',
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS attempts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  game_id TEXT NOT NULL,
  attempt_no INTEGER NOT NULL,
  worker_id TEXT NOT NULL,
  lease_expires REAL NOT NULL,
  status TEXT NOT NULL,
  result TEXT NOT NULL DEFAULT '{}',
  created_at REAL NOT NULL,
  UNIQUE(game_id, attempt_no)
);
CREATE TABLE IF NOT EXISTS results (
  game_id TEXT PRIMARY KEY,
  eval_id TEXT NOT NULL,
  outcome TEXT NOT NULL,
  points TEXT NOT NULL,
  attempts INTEGER NOT NULL,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS practice_jobs (
  id TEXT PRIMARY KEY,
  team_id TEXT NOT NULL REFERENCES teams(id),
  kind TEXT NOT NULL,
  state TEXT NOT NULL,
  config TEXT NOT NULL DEFAULT '{}',
  result TEXT NOT NULL DEFAULT '{}',
  worker_id TEXT NOT NULL DEFAULT '',
  lease_expires REAL NOT NULL DEFAULT 0,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS admin_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  actor TEXT NOT NULL,
  action TEXT NOT NULL,
  detail TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS scheduled_queue ON scheduled_games(eval_id,status,game_no);
CREATE INDEX IF NOT EXISTS attempt_expiry ON attempts(status,lease_expires);
CREATE INDEX IF NOT EXISTS practice_queue ON practice_jobs(state,created_at);
CREATE INDEX IF NOT EXISTS practice_expiry ON practice_jobs(state,lease_expires);
"""


def connect(path: str | Path, *, initialize: bool = True) -> sqlite3.Connection:
    """Open (creating if needed) the SQLite database and apply the schema."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), timeout=30.0, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    if initialize:
        conn.executescript(SCHEMA)
    return conn


def independent_connection(conn: sqlite3.Connection) -> sqlite3.Connection:
    """Open a separate connection for a lease heartbeat on a file-backed DB."""
    path = conn.execute("PRAGMA database_list").fetchone()["file"]
    if not path:
        msg = "background lease renewal requires a file-backed database"
        raise ValueError(msg)
    return connect(path, initialize=False)


def now() -> float:
    """Return the current wall-clock time as a Unix timestamp."""
    return time.time()


def hash_token(token: str) -> str:
    """Return the hex SHA-256 digest used to store team tokens."""
    return hashlib.sha256(token.encode()).hexdigest()


def create_team(conn: sqlite3.Connection, team_id: str, name: str) -> str:
    """Insert a team and return its freshly generated plaintext token."""
    token = secrets.token_urlsafe(24)
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute(
            "INSERT INTO teams(id,name,token_hash,created_at) VALUES(?,?,?,?)",
            (team_id, name, hash_token(token), now()),
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return token


def auth_team(conn: sqlite3.Connection, token: str) -> dict[str, Any] | None:
    """Return the team row matching a plaintext token, or None if unknown."""
    row = conn.execute("SELECT * FROM teams WHERE token_hash=?", (hash_token(token),)).fetchone()
    return dict(row) if row else None


def get_meta(conn: sqlite3.Connection, key: str, default: str = "") -> str:
    """Return a metadata value from the `meta` table, or `default`."""
    row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row["value"] if row else default


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    """Insert or update a metadata value in the `meta` table."""
    conn.execute(
        "INSERT INTO meta(key,value) VALUES(?,?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, value),
    )


def log_admin(conn: sqlite3.Connection, actor: str, action: str, detail: str = "") -> None:
    """Append an administrator action to the audit log."""
    conn.execute(
        "INSERT INTO admin_log(actor,action,detail,created_at) VALUES(?,?,?,?)",
        (actor, action, detail, now()),
    )


def dumps(obj: object) -> str:
    """Serialize an object to canonical compact JSON."""
    return json.dumps(obj, separators=(",", ":"), sort_keys=True)
