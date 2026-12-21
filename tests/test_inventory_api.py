import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.api import create_app
from backend.database import SQLiteInventoryStore


class InventoryAPITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        path = Path(self.temp.name) / "inventory.db"
        self.client = TestClient(create_app(SQLiteInventoryStore(path)))
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        response = self.client.post("/shirts", json={
            "shirt_id": "blue_stripes", "name": "Blue stripes", "status": "clean",
        })
        self.assertEqual(response.status_code, 201, response.text)

    def test_inventory_routes_and_history(self):
        self.assertEqual(self.client.get("/health").status_code, 200)
        self.assertEqual(self.client.get("/shirts").json()[0]["status"], "clean")
        move = {
            "event_id": "clean-camera:photo1", "shirt_id": "blue_stripes",
            "bin_name": "clean", "action": "remove", "source": "clean_photo1.jpg",
        }
        response = self.client.post("/movements", json=move)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["new_status"], "in_use")
        self.assertEqual(self.client.post("/movements", json=move).json(), response.json())
        self.assertEqual(self.client.get("/inventory/summary").json(),
                         {"clean": 0, "dirty": 0, "in_use": 1, "total": 1})
        self.assertEqual(self.client.get("/shirts/blue_stripes").json()["status"], "in_use")
        self.assertEqual(len(self.client.get("/events?shirt_id=blue_stripes").json()), 1)

    def test_prediction_review_and_confirm(self):
        prediction = {
            "event_id": "dirty-camera:photo2", "predicted_class": "blue_stripes",
            "probability": 0.95, "bin_name": "dirty", "action": "place",
            "source": "dirty_0002.jpg", "status": "classified",
        }
        self.assertEqual(self.client.post("/predictions", json=prediction).status_code, 409)
        response = self.client.post("/predictions", json={**prediction, "confirmed": True})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["new_status"], "dirty")
        self.assertEqual(self.client.get("/inventory/summary").json()["dirty"], 1)

    def test_invalid_missing_and_conflicting_inputs(self):
        self.assertEqual(self.client.get("/shirts/not_registered").status_code, 404)
        self.assertEqual(self.client.post("/movements", json={
            "event_id": "1", "shirt_id": "blue_stripes", "bin_name": "dirty", "action": "remove",
        }).status_code, 409)
        self.assertEqual(self.client.post("/movements", json={
            "event_id": "1", "shirt_id": "blue_stripes", "bin_name": "dirty",
        }).status_code, 422)
        self.assertEqual(self.client.post("/shirts", json={
            "shirt_id": "blue_stripes", "name": "Duplicate", "status": "dirty",
        }).status_code, 409)
        self.assertEqual(self.client.get("/events?limit=501").status_code, 422)
        self.assertEqual(self.client.get("/events").json(), [])

    def test_failed_classifier_output_cannot_update_inventory(self):
        response = self.client.post("/predictions", json={
            "event_id": "1", "predicted_class": "blue_stripes", "probability": 1,
            "bin_name": "dirty", "action": "place", "source": "file.jpg",
            "confirmed": True, "status": "failed",
        })
        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.client.get("/inventory/summary").json()["clean"], 1)


if __name__ == "__main__":
    unittest.main()
