"""The recording: one SQLite row per request, bodies compressed, credentials never stored."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, fields
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY,
    started REAL NOT NULL,
    first_byte REAL,
    first_token REAL,
    finished REAL,
    method TEXT NOT NULL,
    path TEXT NOT NULL,
    upstream TEXT NOT NULL,
    api TEXT NOT NULL,
    key TEXT NOT NULL,
    model TEXT NOT NULL,
    stream INTEGER NOT NULL,
    status INTEGER,
    content_type TEXT NOT NULL,
    injected INTEGER NOT NULL,
    error TEXT NOT NULL,
    request BLOB NOT NULL,
    response BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS requests_started ON requests(started);
"""


@dataclass
class Record:
    id: int
    started: float
    method: str = "POST"
    path: str = ""
    upstream: str = ""
    api: str = "other"
    key: str = ""  # first 8 hex digits of sha256(credential): tells keys apart, reveals nothing
    model: str = ""
    stream: bool = False
    status: int | None = None
    first_byte: float | None = None
    first_token: float | None = None
    finished: float | None = None
    content_type: str = ""
    injected: bool = False  # cachetap asked for usage the client did not ask for
    error: str = ""
    request: bytes = b""
    response: bytes = b""

    @property
    def ttft(self) -> float | None:
        return self.first_token - self.started if self.first_token is not None else None

    @property
    def duration(self) -> float | None:
        return self.finished - self.started if self.finished is not None else None


COLUMNS = [f.name for f in fields(Record)]


def key_id(credential: str | None) -> str:
    return hashlib.sha256(credential.encode()).hexdigest()[:8] if credential else ""


class Store:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.executescript(SCHEMA)
        self._next = self.max_id() + 1

    def max_id(self) -> int:
        row = self._db.execute("SELECT COALESCE(MAX(id), 0) FROM requests").fetchone()
        return int(row[0])

    def next_id(self) -> int:
        with self._lock:
            rid, self._next = self._next, self._next + 1
            return rid

    def save(self, rec: Record) -> None:
        values = []
        for name in COLUMNS:
            value = getattr(rec, name)
            if name in ("request", "response"):
                value = zlib.compress(bytes(value), 6)
            elif isinstance(value, bool):
                value = int(value)
            values.append(value)
        marks = ",".join("?" for _ in COLUMNS)
        with self._lock:
            self._db.execute(
                f"INSERT OR REPLACE INTO requests ({','.join(COLUMNS)}) VALUES ({marks})", values
            )

    def records(
        self, since: float | None = None, first: int | None = None, only: int | None = None
    ) -> Iterator[Record]:
        query, args = f"SELECT {','.join(COLUMNS)} FROM requests", []
        where = []
        if since is not None:
            where.append("started >= ?")
            args.append(since)
        if first is not None:
            where.append("id >= ?")
            args.append(first)
        if only is not None:
            where.append("id = ?")
            args.append(only)
        if where:
            query += " WHERE " + " AND ".join(where)
        query += " ORDER BY id"
        for row in self._db.execute(query, args).fetchall():
            data = dict(zip(COLUMNS, row, strict=True))
            data["request"] = zlib.decompress(data["request"])
            data["response"] = zlib.decompress(data["response"])
            data["stream"] = bool(data["stream"])
            data["injected"] = bool(data["injected"])
            yield Record(**data)

    def get(self, rid: int) -> Record | None:
        return next(self.records(only=rid), None)

    def close(self) -> None:
        with self._lock:
            self._db.close()
