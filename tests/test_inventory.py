import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from backend.database import SQLiteInventoryStore
from backend.inventory import InventoryService
from backend.models import Conflict, InvalidMovement, NotFound, ReviewRequired, ShirtStatus


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "inventory.db"
        self.store = SQLiteInventoryStore(self.path)
        self.store.initialize()
        self.service = InventoryService(self.store)
        self.service.register_shirt("pink", "Pink shirt", "clean")
        self.service.register_shirt("navy", "Navy shirt", "dirty")

    def test_counts_and_movement_history(self):
        self.assertEqual(self.service.summary(), {"clean": 1, "dirty": 1, "in_use": 0, "total": 2})
        first = self.service.record_movement("1", "pink", "clean", "remove")
        self.assertEqual(first.previous_status, ShirtStatus.CLEAN)
        self.assertEqual(first.new_status, ShirtStatus.IN_USE)
        self.assertEqual(self.service.summary(), {"clean": 0, "dirty": 1, "in_use": 1, "total": 2})
        self.service.record_movement("2", "pink", "dirty", "place", source="dirty_0001.jpg")
        self.assertEqual(self.service.summary(), {"clean": 0, "dirty": 2, "in_use": 0, "total": 2})
        self.assertEqual([e.movement.event_id for e in self.service.list_events("pink")], ["2", "1"])
        reopened = InventoryService(SQLiteInventoryStore(self.path))
        self.assertEqual(reopened.get_shirt("pink").status, ShirtStatus.DIRTY)
        self.assertEqual(len(reopened.list_events()), 2)

    def test_replay_after_later_movement_returns_original_event(self):
        first = self.service.record_movement("1", "pink", "dirty", "place")
        self.service.record_movement("2", "pink", "dirty", "remove")
        replay = self.service.record_movement("1", "pink", "dirty", "place")
        self.assertEqual(first, replay)
        self.assertEqual(self.service.get_shirt("pink").status, ShirtStatus.IN_USE)
        self.assertEqual(len(self.service.list_events()), 2)

    def test_duplicate_event_conflict_does_not_change_status(self):
        self.service.record_movement("1", "pink", "dirty", "place")
        with self.assertRaises(Conflict):
            self.service.record_movement("1", "navy", "clean", "place")
        self.assertEqual(self.service.get_shirt("navy").status, ShirtStatus.DIRTY)
        self.assertEqual(len(self.service.list_events()), 1)

    def test_removing_from_wrong_bin_rolls_back(self):
        with self.assertRaises(Conflict):
            self.service.record_movement("1", "pink", "dirty", "remove")
        self.assertEqual(self.service.get_shirt("pink").status, ShirtStatus.CLEAN)
        self.assertEqual(self.service.list_events(), [])

    def test_repeat_placement_keeps_counts_and_updated_at(self):
        before = self.service.get_shirt("pink")
        event = self.service.record_movement("1", "pink", "clean", "place")
        self.assertEqual(event.previous_status, event.new_status)
        self.assertEqual(self.service.get_shirt("pink"), before)
        self.assertEqual(self.service.summary()["clean"], 1)

    def test_unknown_and_duplicate_shirts(self):
        with self.assertRaises(Conflict):
            self.service.register_shirt("pink", "Duplicate", "dirty")
        with self.assertRaises(NotFound):
            self.service.record_movement("1", "unregistered", "clean", "place")
        with self.assertRaises(NotFound):
            self.service.list_events("unregistered")
        self.assertEqual(self.service.list_events(), [])

    def test_invalid_input(self):
        for confidence in (float("nan"), -1, 1.1, True, "0.5"):
            with self.subTest(confidence=confidence), self.assertRaises(InvalidMovement):
                self.service.record_movement("1", "pink", "dirty", "place", confidence=confidence)
        with self.assertRaises(InvalidMovement):
            self.service.record_movement("1", "pink", "wrong", "place")
        with self.assertRaises(InvalidMovement):
            self.service.register_shirt("pink/other", "Other", "clean")
        self.assertEqual(self.service.list_events(), [])

    def test_prediction_requires_confirmation(self):
        with self.assertRaises(ReviewRequired):
            self.service.record_prediction("1", "pink", 0.99, "dirty", "place", source="file.jpg")
        self.assertEqual(self.service.list_events(), [])
        event = self.service.record_prediction(
            "1", "pink", 0.60, "dirty", "place", source="file.jpg", confirmed=True
        )
        self.assertEqual(event.new_status, ShirtStatus.DIRTY)
        self.assertEqual(event.movement.confidence, 0.60)

    def test_automatic_prediction_gate(self):
        service = InventoryService(self.store, allow_auto_predictions=True, min_confidence=0.90)
        with self.assertRaises(ReviewRequired):
            service.record_prediction("1", "pink", 0.89, "dirty", "place", source="file.jpg")
        service.record_prediction("1", "pink", 0.90, "dirty", "place", source="file.jpg")
        self.assertEqual(service.get_shirt("pink").status, ShirtStatus.DIRTY)

    def test_concurrent_duplicate_event_is_atomic(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(
                lambda _: self.service.record_movement("dup", "pink", "dirty", "place"),
                range(8),
            ))
        self.assertTrue(all(event == results[0] for event in results))
        self.assertEqual(len(self.service.list_events()), 1)
        self.assertEqual(self.service.summary()["dirty"], 2)


if __name__ == "__main__":
    unittest.main()
