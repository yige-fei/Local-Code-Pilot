"""Local SQLite chat history for the web interface (standard library only).

The database lives outside the source repository, by default in the user's
application-data folder (macOS: ~/Library/Application Support/LocalCodePilot).
Set LOCALCODEPILOT_DATA_DIR to choose another folder. Nothing is synced or sent
anywhere. The folder is created owner-only (0700) and the file is 0600.

Schema (PRAGMA user_version = 1):

    conversations(id TEXT PRIMARY KEY,        -- 32 hex characters (uuid4)
                  title TEXT NOT NULL,
                  created_at TEXT NOT NULL,   -- ISO 8601 UTC
                  updated_at TEXT NOT NULL,
                  activity INTEGER NOT NULL)  -- increases on every change; orders the sidebar

    messages(id INTEGER PRIMARY KEY AUTOINCREMENT,
             conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
             role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
             content TEXT NOT NULL,           -- the user's text, or the model's answer
             function TEXT NOT NULL,          -- general | search | investigate | debug | agent
             model TEXT,                      -- model that answered (assistant rows)
             status TEXT,                     -- backend status code, e.g. LOCAL_OLLAMA_ERROR
             level TEXT,                      -- success | info | warning | error
             error INTEGER NOT NULL DEFAULT 0,
             elapsed_ms INTEGER,
             report TEXT,                     -- JSON: the evidence report shown under
                                              -- "Sources & diagnostics" (no raw model payloads)
             created_at TEXT NOT NULL)
"""

import json
import os
import sqlite3
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
MAX_TITLE_CHARS = 120
MAX_REPORT_BYTES = 256 * 1024
FUNCTIONS = ("general", "search", "investigate", "debug", "agent")
REPOSITORY_ROOT = Path(__file__).resolve().parent.parent

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    activity INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    function TEXT NOT NULL,
    model TEXT,
    status TEXT,
    level TEXT,
    error INTEGER NOT NULL DEFAULT 0,
    elapsed_ms INTEGER,
    report TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_by_conversation ON messages(conversation_id, id);
CREATE INDEX IF NOT EXISTS conversations_by_activity ON conversations(activity);
"""


_NEXT = "(SELECT COALESCE(MAX(activity), 0) + 1 FROM conversations)"


def default_data_dir() -> Path:
    override = os.environ.get("LOCALCODEPILOT_DATA_DIR")
    if override:
        return Path(override).expanduser()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "LocalCodePilot"
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "localcodepilot"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def clean_title(title: Any) -> str:
    """One line, no control characters, bounded."""
    text = " ".join(str(title or "").split())
    text = "".join(ch for ch in text if ch.isprintable())
    return text[:MAX_TITLE_CHARS].strip()


def title_from(text: str) -> str:
    """A conversation title from the first message (no model call)."""
    for line in text.splitlines():
        line = clean_title(line)
        if line:
            return line if len(line) <= 60 else line[:57].rstrip() + "…"
    return "New chat"


class ChatStore:
    def __init__(self, path: Path | None = None):
        path = Path(path) if path else default_data_dir() / "chats.sqlite3"
        resolved = path.expanduser().resolve()
        if resolved.is_relative_to(REPOSITORY_ROOT):
            raise ValueError("Chat history must be stored outside the source repository.")
        resolved.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = resolved
        with self._connect() as db:
            db.executescript(_SCHEMA)
            db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        os.chmod(self.path, 0o600)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def _run(self, fn):
        db = self._connect()
        try:
            with db:  # one transaction
                return fn(db)
        finally:
            db.close()

    # ---------------------------------------------------------------- conversations
    def list_conversations(self) -> list[dict[str, Any]]:
        rows = self._run(lambda db: db.execute(
            "SELECT id, title, created_at, updated_at FROM conversations "
            "ORDER BY activity DESC").fetchall())
        return [dict(r) for r in rows]

    def create(self, title: str = "") -> dict[str, Any]:
        now = _now()
        row = {"id": uuid.uuid4().hex, "title": clean_title(title) or "New chat",
               "created_at": now, "updated_at": now}
        self._run(lambda db: db.execute(
            "INSERT INTO conversations (id, title, created_at, updated_at, activity) "
            f"VALUES (:id, :title, :created_at, :updated_at, {_NEXT})", row))
        return row

    def get(self, conversation_id: str) -> dict[str, Any] | None:
        def read(db):
            head = db.execute("SELECT id, title, created_at, updated_at FROM conversations "
                              "WHERE id = ?", (conversation_id,)).fetchone()
            if head is None:
                return None
            rows = db.execute("SELECT * FROM messages WHERE conversation_id = ? ORDER BY id",
                              (conversation_id,)).fetchall()
            return {**dict(head), "messages": [self._message(r) for r in rows]}
        return self._run(read)

    def exists(self, conversation_id: str) -> bool:
        return self._run(lambda db: db.execute(
            "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)).fetchone()) is not None

    def rename(self, conversation_id: str, title: str) -> dict[str, Any] | None:
        title = clean_title(title)
        if not title:
            raise ValueError("Title cannot be empty.")
        changed = self._run(lambda db: db.execute(
            "UPDATE conversations SET title = ? WHERE id = ?", (title, conversation_id)).rowcount)
        return self.summary(conversation_id) if changed else None

    def delete(self, conversation_id: str) -> bool:
        return bool(self._run(lambda db: db.execute(
            "DELETE FROM conversations WHERE id = ?", (conversation_id,)).rowcount))

    def summary(self, conversation_id: str) -> dict[str, Any] | None:
        row = self._run(lambda db: db.execute(
            "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ?",
            (conversation_id,)).fetchone())
        return dict(row) if row else None

    # ---------------------------------------------------------------- messages
    def add_message(self, conversation_id: str, role: str, content: str, function: str, *,
                    model: str | None = None, status: str | None = None,
                    level: str | None = None, error: bool = False,
                    elapsed_ms: int | None = None, report: dict[str, Any] | None = None,
                    retitle: bool = False) -> dict[str, Any]:
        if function not in FUNCTIONS:
            raise ValueError("Unknown function")
        now = _now()
        encoded = _encode_report(report)

        def write(db):
            cursor = db.execute(
                "INSERT INTO messages (conversation_id, role, content, function, model, status, "
                "level, error, elapsed_ms, report, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (conversation_id, role, content, function, model, status, level, int(error),
                 elapsed_ms, encoded, now))
            db.execute(f"UPDATE conversations SET updated_at = ?, activity = {_NEXT} WHERE id = ?",
                       (now, conversation_id))
            if retitle:
                db.execute("UPDATE conversations SET title = ? WHERE id = ? AND title = 'New chat'",
                           (title_from(content), conversation_id))
            return db.execute("SELECT * FROM messages WHERE id = ?", (cursor.lastrowid,)).fetchone()
        return self._message(self._run(write))

    @staticmethod
    def _message(row: sqlite3.Row) -> dict[str, Any]:
        message = dict(row)
        message["error"] = bool(message["error"])
        message["report"] = json.loads(message["report"]) if message["report"] else None
        message.pop("conversation_id", None)
        return message


def _encode_report(report: dict[str, Any] | None) -> str | None:
    """JSON for the evidence report, bounded. Oversized reports keep their status,
    summary and citations but drop the bulky evidence text."""
    if report is None:
        return None
    text = json.dumps(report, default=str, ensure_ascii=False)
    if len(text.encode("utf-8")) <= MAX_REPORT_BYTES:
        return text
    slim = {k: report.get(k) for k in ("status", "level", "summary", "detail", "citations",
                                       "notes", "debug", "investigation", "agent_request") if k in report}
    if type(report.get("agent_run")) is dict:  # keep the trace's structure; drop bulky tool output first
        run = dict(report["agent_run"])
        reported = dict(run.get("reported") or {})
        if type(reported.get("tool_result")) is dict:
            reported["tool_result"] = {**reported["tool_result"], "structured": {"omitted": "too large"}}
        run["reported"] = reported or None
        slim["agent_run"] = run
    slim["truncated_report"] = True
    text = json.dumps(slim, default=str, ensure_ascii=False)
    if len(text.encode("utf-8")) > MAX_REPORT_BYTES:
        text = json.dumps({k: slim.get(k) for k in ("status", "level", "summary", "truncated_report")},
                          default=str, ensure_ascii=False)[:MAX_REPORT_BYTES // 2]
    return text
