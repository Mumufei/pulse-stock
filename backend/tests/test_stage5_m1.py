import unittest

from fastapi.testclient import TestClient

from app.main import app
from app.stage5_m1 import get_latest_ticket, get_meta


class Stage5M1Test(unittest.TestCase):
    def test_latest_m1_payload_has_300_tickets(self):
        meta = get_meta()
        self.assertEqual(meta["stage"], 5)
        self.assertEqual(meta["mode"], "offline_research")
        self.assertEqual(meta["snapshot_date"], "2026-12-11")
        self.assertEqual(meta["n_stocks"], 300)

    def test_m1_api_returns_600519_ticket(self):
        client = TestClient(app)
        response = client.get("/api/v1/stocks/600519/m1")
        self.assertEqual(response.status_code, 200)
        ticket = response.json()["ticket"]
        self.assertEqual(ticket["action"], "HOLD")
        self.assertEqual(ticket["gate_reason"], "HIGH_ENTROPY")
        self.assertEqual(ticket["n_active"], 36)
        self.assertEqual(ticket["kit_source"], "proxy")
        self.assertIsNone(ticket["target_weight"])

    def test_m1_api_returns_404_for_uncovered_stock(self):
        client = TestClient(app)
        response = client.get("/api/v1/stocks/600001/m1")
        self.assertEqual(response.status_code, 404)

    def test_m1_ticket_lookup_uses_normalized_code(self):
        self.assertIsNotNone(get_latest_ticket("000001"))
        self.assertIsNone(get_latest_ticket("600001"))
