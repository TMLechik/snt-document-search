import json
import unittest
from functools import partial
from unittest.mock import Mock

from fastapi.testclient import TestClient

from snt_search.api import create_app
from snt_search.chunks import Chunk
from snt_search.search.bm25 import search


CORPUS: list[Chunk] = [
    {
        "chunk_id": "pdf-chunk",
        "source_id": "demo-charter",
        "source_type": "pdf",
        "text": "Взносы перечисляют на расчётный счёт.",
        "coordinates": {"page_number": 2, "clause": "3.1"},
    },
    {
        "chunk_id": "transcript-chunk",
        "source_id": "demo-meeting",
        "source_type": "transcript",
        "text": "Обсудили взносы на освещение.",
        "coordinates": {"line_start": 3, "line_end": 4, "segment": 1, "timestamp": "00:02:30"},
    },
]


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.generate = Mock()
        self.client = TestClient(create_app(partial(search, CORPUS), self.generate))
        self.addCleanup(self.client.close)

    def test_health(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})
        self.generate.assert_not_called()

    def test_search_returns_filtered_hits_with_original_coordinates(self) -> None:
        for chunk in CORPUS:
            with self.subTest(source=chunk["source_type"]):
                response = self.client.post(
                    "/search",
                    json={"query": "взносы", "source": chunk["source_id"], "top_k": 1},
                )
                self.assertEqual(response.status_code, 200)
                hit, = response.json()["results"]
                self.assertGreater(hit.pop("score"), 0)
                self.assertEqual(hit, chunk)
        self.generate.assert_not_called()

    def test_answer_with_citation(self) -> None:
        self.generate.return_value = json.dumps({
            "status": "answered",
            "answer": "На расчётный счёт.",
            "citation_ids": [1],
            "missing": None,
        })
        response = self.client.post("/answer", json={"query": "Куда платить взносы?", "source": "pdf"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "status": "answered",
            "text": "На расчётный счёт.",
            "citations": [{
                "id": 1,
                "chunk_id": "pdf-chunk",
                "source_id": "demo-charter",
                "source_type": "pdf",
                "coordinates": {"page_number": 2, "clause": "3.1"},
            }],
        })
        self.generate.assert_called_once()

    def test_model_refusal(self) -> None:
        self.generate.return_value = json.dumps({
            "status": "insufficient_evidence",
            "answer": None,
            "citation_ids": [],
            "missing": "Нет срока уплаты.",
        })
        response = self.client.post("/answer", json={"query": "Когда платить взносы?"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "status": "insufficient_evidence", "text": "Нет срока уплаты.", "citations": [],
        })
        self.generate.assert_called_once()

    def test_empty_search_refuses_without_calling_model(self) -> None:
        response = self.client.post("/answer", json={"query": "взносы", "source": "another-source"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "insufficient_evidence")
        self.assertEqual(response.json()["citations"], [])
        self.generate.assert_not_called()

    def test_unavailable_model(self) -> None:
        self.generate.side_effect = ConnectionError("Demo model is unavailable")
        response = self.client.post("/answer", json={"query": "Куда платить взносы?"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["status"], "model_error")
        self.assertEqual(response.json()["citations"], [])

    def test_invalid_requests(self) -> None:
        for route, payload in (
            ("/search", {"query": "..."}),
            ("/search", {"query": "взносы", "top_k": 0}),
            ("/search", {"query": "взносы", "top_k": 51}),
            ("/search", {"query": "взносы", "top_k": "5"}),
            ("/search", {"query": "взносы", "source": " "}),
            ("/answer", {"query": " "}),
            ("/answer", {"query": "взносы", "top_k": 4}),
        ):
            with self.subTest(route=route, payload=payload):
                self.assertEqual(self.client.post(route, json=payload).status_code, 422)
        self.generate.assert_not_called()
