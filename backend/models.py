"""Inventory domain records, actions and errors; independent of storage and HTTP."""

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum


class ShirtStatus(str, Enum):
    CLEAN = "clean"
    DIRTY = "dirty"
    IN_USE = "in_use"


class BinName(str, Enum):
    CLEAN = "clean"
    DIRTY = "dirty"


class Action(str, Enum):
    PLACE = "place"
    REMOVE = "remove"


class InventoryError(Exception):
    """Base class for expected inventory errors."""


class NotFound(InventoryError):
    pass


class Conflict(InventoryError):
    pass


class InvalidMovement(InventoryError):
    pass


class ReviewRequired(InventoryError):
    pass


def utc_now():
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class Shirt:
    shirt_id: str
    name: str
    status: ShirtStatus
    updated_at: str


@dataclass(frozen=True)
class Movement:
    event_id: str
    shirt_id: str
    bin_name: BinName
    action: Action
    source: str | None = None
    confidence: float | None = None


@dataclass(frozen=True)
class InventoryEvent:
    movement: Movement
    previous_status: ShirtStatus
    new_status: ShirtStatus
    occurred_at: str
