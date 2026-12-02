
import sys
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

TASK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_DIR))

import app.main as module


class FakeService:
    def load(self):
         pass
    def __init__(self):
        self.model = object()
        self.documents = [{
            "id": "1",
            "source": "test.txt",
            "page": 1,
            "section": "Testing",
            "doc_type": "TXT",
            "text": "Java and Spring Boot application development"
        }]

    def search(self, request):
        return [{
            "source": "test.txt",
            "page": 1,
            "section": "Testing",
            "score": 0.95,
            "text": "Java and Spring Boot application development",
            "doc_type": "TXT"
        }][:request.top_k]

    def add_document(self, filename, text, doc_type):
        return 1


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(module, "service", FakeService())
    with TestClient(module.app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_search_success(client):
    response = client.post(
        "/search",
        headers={"X-API-Key": "assessment-local-key"},
        json={"query": "Java development", "top_k": 3}
    )
    assert response.status_code == 200
    assert response.json()["results"][0]["source"] == "test.txt"


def test_search_requires_api_key(client):
    response = client.post("/search", json={"query": "Java"})
    assert response.status_code == 401


def test_search_rejects_invalid_top_k(client):
    response = client.post(
        "/search",
        headers={"X-API-Key": "assessment-local-key"},
        json={"query": "Java", "top_k": 25}
    )
    assert response.status_code == 422


def test_search_rejects_short_query(client):
    response = client.post(
        "/search",
        headers={"X-API-Key": "assessment-local-key"},
        json={"query": "a"}
    )
    assert response.status_code == 422


def test_upload_txt(client):
    response = client.post(
        "/documents",
        headers={"X-API-Key": "assessment-local-key"},
        files={"file": ("new.txt", b"Sample uploaded content", "text/plain")}
    )
    assert response.status_code == 200
    assert response.json()["chunks_indexed"] == 1
