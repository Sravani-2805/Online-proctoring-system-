"""SQLite storage for exam sessions and the timestamped events they produce."""
import sqlite3
import time
from contextlib import contextmanager

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  candidate TEXT NOT NULL,
  exam TEXT DEFAULT '',
  source TEXT DEFAULT '',
  started REAL NOT NULL,
  ended REAL,
  insight TEXT,
  risk_score INTEGER
);
CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id INTEGER NOT NULL REFERENCES sessions(id),
  ts REAL NOT NULL,
  offset_sec REAL NOT NULL,
  kind TEXT NOT NULL,
  severity INTEGER NOT NULL,
  detail TEXT DEFAULT '',
  snapshot TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id);
"""


class Store:
    def __init__(self, path):
        self.path = str(path)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        c = sqlite3.connect(self.path, timeout=30)
        c.row_factory = sqlite3.Row
        try:
            c.execute("PRAGMA journal_mode=WAL")  # several exam sessions can write at once
            yield c
            c.commit()
        finally:
            c.close()

    # ---- sessions ----
    def start_session(self, candidate, exam="", source=""):
        with self._conn() as c:
            cur = c.execute("INSERT INTO sessions(candidate,exam,source,started) VALUES(?,?,?,?)",
                            (candidate, exam, str(source), time.time()))
            return cur.lastrowid

    def end_session(self, sid, risk_score=None):
        with self._conn() as c:
            c.execute("UPDATE sessions SET ended=?, risk_score=? WHERE id=?", (time.time(), risk_score, sid))

    def set_insight(self, sid, text, risk_score=None):
        with self._conn() as c:
            c.execute("UPDATE sessions SET insight=?, risk_score=COALESCE(?,risk_score) WHERE id=?",
                      (text, risk_score, sid))

    def get_session(self, sid):
        with self._conn() as c:
            r = c.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
            return dict(r) if r else None

    def list_sessions(self):
        with self._conn() as c:
            rows = c.execute("""SELECT s.*, (SELECT COUNT(*) FROM events e WHERE e.session_id=s.id) AS n_events
                                FROM sessions s ORDER BY s.id DESC""").fetchall()
            return [dict(r) for r in rows]

    # ---- events ----
    def add_event(self, sid, ts, offset_sec, kind, severity, detail="", snapshot=None):
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO events(session_id,ts,offset_sec,kind,severity,detail,snapshot) VALUES(?,?,?,?,?,?,?)",
                (sid, ts, offset_sec, kind, severity, detail, snapshot))
            return cur.lastrowid

    def events(self, sid):
        with self._conn() as c:
            rows = c.execute("SELECT * FROM events WHERE session_id=? ORDER BY offset_sec", (sid,)).fetchall()
            return [dict(r) for r in rows]
