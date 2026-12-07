import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from paperpilot.api import app, get_pilot


@pytest.fixture
def client(make_pilot):
    pilot = make_pilot()
    pilot.ingest_documents([Document(page_content="Conformal prediction gives intervals.",
                                     metadata={"source": "paper.pdf", "page": 1})])
    app.dependency_overrides[get_pilot] = lambda: pilot
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_ask_returns_answer_and_sources(client):
    res = client.post("/ask", json={"question": "What gives intervals?", "k": 1})
    assert res.status_code == 200
    assert res.json()["sources"][0]["label"] == "paper.pdf, p. 1"


def test_ask_validates_input(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "valid question", "k": 0}).status_code == 422
