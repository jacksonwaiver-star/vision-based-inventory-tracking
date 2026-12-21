"""Storage contract and atomic SQLite implementation."""

from contextlib import closing, contextmanager
from pathlib import Path
import sqlite3
from typing import Callable, Protocol

from .models import (
    Action, BinName, Conflict, InventoryEvent, Movement, NotFound,
    Shirt, ShirtStatus, utc_now,
)

DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "local_images" / "inventory.db"


class InventoryStore(Protocol):
    """A DynamoDB implementation can satisfy the same transaction contract."""

    def initialize(self) -> None: ...
    def create_shirt(self, shirt: Shirt) -> Shirt: ...
    def get_shirt(self, shirt_id: str) -> Shirt: ...
    def list_shirts(self) -> list[Shirt]: ...
    def list_events(self, shirt_id: str | None = None, limit: int = 100) -> list[InventoryEvent]: ...
    def apply_movement(
        self, movement: Movement, transition: Callable[[ShirtStatus, Movement], ShirtStatus]
    ) -> InventoryEvent:
        """Atomically check event identity, transition current state and save the event."""
        ...


SCHEMA = """
CREATE TABLE IF NOT EXISTS shirts (
    shirt_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('clean', 'dirty', 'in_use')),
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS inventory_events (
    event_id TEXT PRIMARY KEY,
    shirt_id TEXT NOT NULL REFERENCES shirts(shirt_id),
    bin_name TEXT NOT NULL CHECK (bin_name IN ('clean', 'dirty')),
    action TEXT NOT NULL CHECK (action IN ('place', 'remove')),
    source TEXT,
    confidence REAL CHECK (confidence IS NULL OR (confidence >= 0 AND confidence <= 1)),
    previous_status TEXT NOT NULL CHECK (previous_status IN ('clean', 'dirty', 'in_use')),
    new_status TEXT NOT NULL CHECK (new_status IN ('clean', 'dirty', 'in_use')),
    occurred_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_by_shirt
    ON inventory_events(shirt_id, occurred_at DESC);
"""


def _shirt(row):
    if row is None:
        raise NotFound("Shirt is not registered")
    return Shirt(row["shirt_id"], row["name"], ShirtStatus(row["status"]), row["updated_at"])


def _event(row):
    movement = Movement(
        event_id=row["event_id"], shirt_id=row["shirt_id"],
        bin_name=BinName(row["bin_name"]), action=Action(row["action"]),
        source=row["source"], confidence=row["confidence"],
    )
    return InventoryEvent(
        movement, ShirtStatus(row["previous_status"]), ShirtStatus(row["new_status"]),
        row["occurred_at"],
    )


class SQLiteInventoryStore:
    def __init__(self, path=DEFAULT_DB_PATH):
        self.path = Path(path)

    @contextmanager
    def _connection(self):
        # A new connection per operation is safe for FastAPI worker threads.
        with closing(sqlite3.connect(self.path, timeout=5)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            with conn:
                yield conn

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as conn:
            conn.executescript(SCHEMA)

    def create_shirt(self, shirt):
        with self._connection() as conn:
            try:
                conn.execute(
                    "INSERT INTO shirts (shirt_id, name, status, updated_at) VALUES (?, ?, ?, ?)",
                    (shirt.shirt_id, shirt.name, shirt.status.value, shirt.updated_at),
                )
            except sqlite3.IntegrityError as error:
                raise Conflict(f"Shirt '{shirt.shirt_id}' is already registered") from error
        return shirt

    def get_shirt(self, shirt_id):
        with self._connection() as conn:
            return _shirt(conn.execute(
                "SELECT * FROM shirts WHERE shirt_id = ?", (shirt_id,)
            ).fetchone())

    def list_shirts(self):
        with self._connection() as conn:
            return [_shirt(row) for row in conn.execute("SELECT * FROM shirts ORDER BY shirt_id")]

    def list_events(self, shirt_id=None, limit=100):
        with self._connection() as conn:
            if shirt_id is None:
                rows = conn.execute(
                    "SELECT * FROM inventory_events ORDER BY occurred_at DESC, event_id DESC LIMIT ?",
                    (limit,),
                )
            else:
                _shirt(conn.execute(
                    "SELECT * FROM shirts WHERE shirt_id = ?", (shirt_id,)
                ).fetchone())
                rows = conn.execute(
                    "SELECT * FROM inventory_events WHERE shirt_id = ? "
                    "ORDER BY occurred_at DESC, event_id DESC LIMIT ?", (shirt_id, limit),
                )
            return [_event(row) for row in rows]

    def apply_movement(self, movement, transition):
        with self._connection() as conn:
            # Acquire the write lock before checking the current state and event ID.
            # The event and shirt status either both commit or both roll back.
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT * FROM inventory_events WHERE event_id = ?", (movement.event_id,)
            ).fetchone()
            if existing is not None:
                event = _event(existing)
                if event.movement != movement:
                    raise Conflict("Event ID already used for a different movement")
                return event

            shirt = _shirt(conn.execute(
                "SELECT * FROM shirts WHERE shirt_id = ?", (movement.shirt_id,)
            ).fetchone())
            new_status = transition(shirt.status, movement)
            now = utc_now()
            conn.execute(
                "INSERT INTO inventory_events "
                "(event_id, shirt_id, bin_name, action, source, confidence, "
                "previous_status, new_status, occurred_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    movement.event_id, movement.shirt_id, movement.bin_name.value,
                    movement.action.value, movement.source, movement.confidence,
                    shirt.status.value, new_status.value, now,
                ),
            )
            if new_status != shirt.status:
                conn.execute(
                    "UPDATE shirts SET status = ?, updated_at = ? WHERE shirt_id = ?",
                    (new_status.value, now, movement.shirt_id),
                )
            return InventoryEvent(movement, shirt.status, new_status, now)
