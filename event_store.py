"""Asynchronous local SQLite storage for monitoring sessions and warning events."""

from __future__ import annotations

import logging
import queue
import sqlite3
import threading
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


LOGGER = logging.getLogger(__name__)
WARNING_TYPES = ("Drowsy", "Yawning", "Distracted")


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class EventStore:
    """Serialize SQLite writes on a worker thread so inference never waits on disk."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._queue: queue.Queue[tuple[str, tuple[Any, ...]] | None] = queue.Queue()
        self._ready = threading.Event()
        self._closed = False
        self._lock = threading.Lock()
        self._initialization_error: str | None = None
        self._last_error: str | None = None
        self._writer = threading.Thread(
            target=self._write_loop,
            name="driver-event-store",
            daemon=True,
        )
        self._writer.start()
        self._ready.wait()
        if self._initialization_error is not None:
            raise RuntimeError(
                f"Could not initialize local event log at {self.path}: "
                f"{self._initialization_error}"
            )

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error or self._initialization_error

    def start_session(self) -> str:
        session_id = str(uuid.uuid4())
        self._enqueue("start_session", (session_id, utc_timestamp()))
        return session_id

    def stop_session(self, session_id: str) -> None:
        self._enqueue("stop_session", (utc_timestamp(), session_id, utc_timestamp()))

    def record_warning(
        self,
        session_id: str,
        event_type: str,
        duration_seconds: float,
        ear: float | None,
        mar: float | None,
        yaw: float | None,
        pitch: float | None,
    ) -> None:
        if event_type not in WARNING_TYPES:
            raise ValueError(f"Unsupported warning event type: {event_type}")
        values = (
            session_id,
            utc_timestamp(),
            event_type,
            max(0.0, duration_seconds),
            ear,
            mar,
            yaw,
            pitch,
        )
        self._enqueue("warning", values)

    def _enqueue(self, operation: str, values: tuple[Any, ...]) -> None:
        if self._closed:
            raise RuntimeError("The local event store is closed.")
        if self.last_error is not None:
            raise RuntimeError(f"Local event log is unavailable: {self.last_error}")
        self._queue.put((operation, values))

    def flush(self) -> None:
        if self._closed:
            raise RuntimeError("The local event store is closed.")
        self._queue.join()
        if self.last_error is not None:
            raise RuntimeError(f"Local event log write failed: {self.last_error}")

    def close(self) -> None:
        if self._closed:
            return
        self._queue.join()
        self._closed = True
        self._queue.put(None)
        self._writer.join(timeout=5.0)
        if self._writer.is_alive():
            raise TimeoutError("The local event log writer did not stop in time.")

    def _write_loop(self) -> None:
        connection: sqlite3.Connection | None = None
        try:
            connection = sqlite3.connect(self.path, timeout=5.0)
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=NORMAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    ended_at TEXT
                );
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    duration_seconds REAL,
                    ear REAL,
                    mar REAL,
                    yaw REAL,
                    pitch REAL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                );
                CREATE INDEX IF NOT EXISTS events_session_timestamp
                    ON events(session_id, timestamp DESC);
                """
            )
            connection.commit()
        except Exception as exc:
            LOGGER.exception("Could not initialize local event database")
            with self._lock:
                self._initialization_error = str(exc)
            self._ready.set()
            if connection is not None:
                connection.close()
            return

        self._ready.set()
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    break
                operation, values = item
                if operation == "start_session":
                    session_id, started_at = values
                    connection.execute(
                        "INSERT INTO sessions(session_id, started_at) VALUES (?, ?)",
                        (session_id, started_at),
                    )
                    connection.execute(
                        """INSERT INTO events(session_id, timestamp, event_type)
                           VALUES (?, ?, 'session_start')""",
                        (session_id, started_at),
                    )
                elif operation == "stop_session":
                    ended_at, session_id, event_timestamp = values
                    connection.execute(
                        "UPDATE sessions SET ended_at = ? WHERE session_id = ?",
                        (ended_at, session_id),
                    )
                    connection.execute(
                        """INSERT INTO events(session_id, timestamp, event_type)
                           VALUES (?, ?, 'session_stop')""",
                        (session_id, event_timestamp),
                    )
                elif operation == "warning":
                    connection.execute(
                        """INSERT INTO events(
                               session_id, timestamp, event_type, duration_seconds,
                               ear, mar, yaw, pitch
                           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                        values,
                    )
                else:
                    raise ValueError(f"Unknown event-store operation: {operation}")
                connection.commit()
            except Exception as exc:
                LOGGER.exception("Could not write event to local event database")
                with self._lock:
                    self._last_error = str(exc)
            finally:
                self._queue.task_done()

        if connection is not None:
            connection.close()

    def _read_connection(self) -> sqlite3.Connection:
        self.flush()
        connection = sqlite3.connect(self.path, timeout=5.0)
        connection.row_factory = sqlite3.Row
        return connection

    def recent_events(
        self, session_id: str | None = None, limit: int = 20
    ) -> list[dict[str, Any]]:
        bounded_limit = max(1, min(int(limit), 200))
        with closing(self._read_connection()) as connection:
            if session_id is None:
                rows = connection.execute(
                    """SELECT * FROM events ORDER BY id DESC LIMIT ?""",
                    (bounded_limit,),
                ).fetchall()
            else:
                rows = connection.execute(
                    """SELECT * FROM events WHERE session_id = ?
                       ORDER BY id DESC LIMIT ?""",
                    (session_id, bounded_limit),
                ).fetchall()
        return [dict(row) for row in rows]

    def summary(self, session_id: str | None) -> dict[str, Any]:
        if session_id is None:
            return {
                "session_id": None,
                "started_at": None,
                "ended_at": None,
                "total_warnings": 0,
                "counts": {warning: 0 for warning in WARNING_TYPES},
                "durations_seconds": {warning: 0.0 for warning in WARNING_TYPES},
            }

        with closing(self._read_connection()) as connection:
            session = connection.execute(
                """SELECT session_id, started_at, ended_at FROM sessions
                   WHERE session_id = ?""",
                (session_id,),
            ).fetchone()
            if session is None:
                return {
                    "session_id": session_id,
                    "started_at": None,
                    "ended_at": None,
                    "total_warnings": 0,
                    "counts": {warning: 0 for warning in WARNING_TYPES},
                    "durations_seconds": {warning: 0.0 for warning in WARNING_TYPES},
                }
            rows = connection.execute(
                """SELECT event_type, COUNT(*) AS count,
                          COALESCE(SUM(duration_seconds), 0.0) AS duration
                   FROM events
                   WHERE session_id = ? AND event_type IN (?, ?, ?)
                   GROUP BY event_type""",
                (session_id, *WARNING_TYPES),
            ).fetchall()

        counts = {warning: 0 for warning in WARNING_TYPES}
        durations = {warning: 0.0 for warning in WARNING_TYPES}
        for row in rows:
            counts[row["event_type"]] = row["count"]
            durations[row["event_type"]] = round(row["duration"], 2)
        return {
            **dict(session),
            "total_warnings": sum(counts.values()),
            "counts": counts,
            "durations_seconds": durations,
        }

    def export_rows(self, session_id: str | None = None) -> list[dict[str, Any]]:
        with closing(self._read_connection()) as connection:
            if session_id is None:
                rows = connection.execute(
                    """SELECT session_id, timestamp, event_type, duration_seconds,
                              ear, mar, yaw, pitch
                       FROM events ORDER BY id ASC"""
                ).fetchall()
            else:
                rows = connection.execute(
                    """SELECT session_id, timestamp, event_type, duration_seconds,
                              ear, mar, yaw, pitch
                       FROM events WHERE session_id = ? ORDER BY id ASC""",
                    (session_id,),
                ).fetchall()
        return [dict(row) for row in rows]
