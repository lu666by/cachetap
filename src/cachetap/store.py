"""The recording: one SQLite row per request, bodies compressed, credentials never stored."""

from __future__ import annotations

import contextlib
import hashlib
import os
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
-- The last number handed out. Requests are numbered when they start and stored when they end.
CREATE TABLE IF NOT EXISTS ids (id INTEGER PRIMARY KEY);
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
BODIES = ("request", "response")


def key_id(credential: str | None) -> str:
    return hashlib.sha256(credential.encode("utf-8", "surrogatepass")).hexdigest()[:8] if credential else ""


class Store:
    """A recording. Several proxies can write to one file; ``write=False`` leaves the file as it is."""

    def __init__(self, path: str | Path, write: bool = True) -> None:
        self.path = str(path)
        if write:  # a new file is for its owner only: it is going to hold prompts
            with contextlib.suppress(OSError):  # SQLite says it better
                os.close(os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600))
        self._db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._lock = threading.Lock()
        if write:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.executescript(SCHEMA)

    def next_id(self) -> int:
        """A number for a request that starts now. No other proxy on this recording gets the same one."""
        with self._lock:
            rid = self._db.execute(
                "INSERT INTO ids SELECT 1 + MAX((SELECT COALESCE(MAX(id), 0) FROM requests),"
                " (SELECT COALESCE(MAX(id), 0) FROM ids))"
            ).lastrowid
            self._db.execute("DELETE FROM ids WHERE id < ?", (rid,))
        return int(rid or 0)

    def save(self, rec: Record) -> None:
        values = []
        for name in COLUMNS:
            value = getattr(rec, name)
            if name in BODIES:
                value = zlib.compress(bytes(value), 6)
            elif isinstance(value, bool):
                value = int(value)
            values.append(value)
        marks = ",".join("?" for _ in COLUMNS)
        with self._lock:
            self._db.execute(f"INSERT INTO requests ({','.join(COLUMNS)}) VALUES ({marks})", values)

    def records(self, since: float | None = None, bodies: bool = True) -> Iterator[Record]:
        """The recorded requests by number. Without ``bodies`` they come light; ``body`` reads one."""
        columns = [c for c in COLUMNS if bodies or c not in BODIES]
        query = f"SELECT {','.join(columns)} FROM requests WHERE started >= ? ORDER BY id"
        for row in self._db.execute(query, (-1e308 if since is None else since,)):
            data = dict(zip(columns, row, strict=True))
            for name in BODIES if bodies else ():
                data[name] = zlib.decompress(data[name])
            data["stream"] = bool(data["stream"])
            data["injected"] = bool(data["injected"])
            yield Record(**data)

    def body(self, rid: int, name: str) -> bytes:
        """One recorded body: ``name`` is "request" or "response"."""
        assert name in BODIES
        with self._lock:
            row = self._db.execute(f"SELECT {name} FROM requests WHERE id = ?", (rid,)).fetchone()
        return zlib.decompress(row[0]) if row else b""

    def close(self) -> None:
        with self._lock:
            self._db.close()
