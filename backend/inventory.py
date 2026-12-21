"""Business rules for the inventory, independent of FastAPI and SQLite."""

import math

from .database import InventoryStore
from .models import (
    Action, BinName, Conflict, InvalidMovement, Movement, ReviewRequired,
    Shirt, ShirtStatus, utc_now,
)


def _text(value, field, max_length):
    if not isinstance(value, str) or not value.strip() or len(value) > max_length:
        raise InvalidMovement(f"{field} must be nonempty and at most {max_length} characters")
    return value.strip()


def _shirt_id(value):
    # Match the classifier's class folder name exactly; use URL-safe path components.
    value = _text(value, "shirt_id", 128)
    if "/" in value or "\\" in value or value in (".", ".."):
        raise InvalidMovement("shirt_id must be a single class label")
    return value


def next_status(current, movement):
    """A placement sets a bin, a removal requires that the shirt be in that bin."""
    target = ShirtStatus(movement.bin_name.value)
    if movement.action == Action.PLACE:
        return target
    if movement.action == Action.REMOVE:
        if current != target:
            raise Conflict(f"Cannot remove from {target.value}; shirt is currently {current.value}")
        return ShirtStatus.IN_USE
    raise InvalidMovement("Unsupported movement action")


class InventoryService:
    def __init__(self, store: InventoryStore, *, allow_auto_predictions=False, min_confidence=0.90):
        if not math.isfinite(min_confidence) or not 0 <= min_confidence <= 1:
            raise ValueError("Minimum confidence must be between 0 and 1")
        self.store = store
        self.allow_auto_predictions = allow_auto_predictions
        self.min_confidence = min_confidence

    def register_shirt(self, shirt_id, name, status):
        shirt_id = _shirt_id(shirt_id)
        name = _text(name, "name", 200)
        try:
            status = ShirtStatus(status)
        except ValueError as error:
            raise InvalidMovement("Unsupported shirt status") from error
        return self.store.create_shirt(Shirt(shirt_id, name, status, utc_now()))

    def get_shirt(self, shirt_id):
        return self.store.get_shirt(_shirt_id(shirt_id))

    def list_shirts(self):
        return self.store.list_shirts()

    def summary(self):
        counts = {status.value: 0 for status in ShirtStatus}
        for shirt in self.list_shirts():
            counts[shirt.status.value] += 1
        return {**counts, "total": sum(counts.values())}

    def list_events(self, shirt_id=None, limit=100):
        if not isinstance(limit, int) or not 1 <= limit <= 500:
            raise InvalidMovement("limit must be between 1 and 500")
        if shirt_id is not None:
            shirt_id = _shirt_id(shirt_id)
        return self.store.list_events(shirt_id, limit)

    def record_movement(self, event_id, shirt_id, bin_name, action, *, source=None, confidence=None):
        """Record an explicit action using a stable event ID for safe retries."""
        event_id = _text(event_id, "event_id", 256)
        shirt_id = _shirt_id(shirt_id)
        try:
            bin_name = BinName(bin_name)
            action = Action(action)
        except ValueError as error:
            raise InvalidMovement("Unsupported bin or action") from error
        if source is not None:
            source = _text(source, "source", 512)
        if confidence is not None:
            if (
                isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
                or not math.isfinite(confidence)
                or not 0 <= confidence <= 1
            ):
                raise InvalidMovement("confidence must be between 0 and 1")
        movement = Movement(event_id, shirt_id, bin_name, action, source, confidence)
        return self.store.apply_movement(movement, next_status)

    def record_prediction(
        self, event_id, predicted_class, probability, bin_name, action, *, source, confirmed=False,
    ):
        """Use the classifier's label after confirmation or explicitly enabled auto-apply."""
        if (
            isinstance(probability, bool)
            or not isinstance(probability, (float, int))
            or not math.isfinite(probability)
            or not 0 <= probability <= 1
        ):
            raise InvalidMovement("probability must be between 0 and 1")
        if not confirmed and (
            not self.allow_auto_predictions or probability < self.min_confidence
        ):
            raise ReviewRequired("Confirm the shirt prediction before updating inventory")
        return self.record_movement(
            event_id, predicted_class, bin_name, action,
            source=source, confidence=probability,
        )
