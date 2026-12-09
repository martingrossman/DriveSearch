import unittest
from unittest.mock import Mock

from fastapi.testclient import TestClient

from drivesearch.web import create_app


class CrossSiteWriteTest(unittest.TestCase):
    def setUp(self):
        store = Mock(review=False)
        # A running job makes an accepted request stop at 409 without starting the indexer.
        store.read_progress.return_value = {"state": "running"}
        self.client = TestClient(create_app(store, Mock(device="cpu")), base_url="http://127.0.0.1:8765")
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def test_same_origin_json_reaches_the_handler(self):
        answer = self.client.post("/api/index", json={"force": True},
                                  headers={"Origin": "http://127.0.0.1:8765"})
        self.assertEqual(answer.status_code, 409)

    def test_json_without_origin_reaches_the_handler(self):
        self.assertEqual(self.client.post("/api/index", json={"force": True}).status_code, 409)

    def test_body_without_json_content_type_is_refused(self):
        # A no-cors fetch with an untyped Blob body sends no Content-Type at all.
        answer = self.client.post("/api/index", content=b'{"force": true}')
        self.assertEqual(answer.status_code, 415)
        answer = self.client.post("/api/index", content=b'{"force": true}', headers={"Content-Type": "text/plain"})
        self.assertEqual(answer.status_code, 415)

    def test_foreign_origin_is_refused(self):
        for origin in ("https://example.com", "http://127.0.0.1:9999", "null"):
            with self.subTest(origin=origin):
                answer = self.client.post("/api/index", json={"force": True}, headers={"Origin": origin})
                self.assertEqual(answer.status_code, 403)

    def test_foreign_origin_cannot_save_review_decisions(self):
        answer = self.client.put("/api/review/frames/1/abc/0/decision", json={},
                                 headers={"Origin": "https://example.com"})
        self.assertEqual(answer.status_code, 403)

    def test_search_accepts_clip_only_parameter(self):
        store = Mock(review=False)
        store.rows.return_value = {}
        with TestClient(create_app(store, Mock(device="cpu")), base_url="http://127.0.0.1:8765") as client:
            answer = client.get("/api/search", params={"q": "car", "clip_only": "true"})
            self.assertEqual(answer.status_code, 200)
            self.assertTrue(answer.json()["clip_only"])


if __name__ == "__main__":
    unittest.main()
