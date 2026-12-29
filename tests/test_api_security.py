import pytest
from fastapi.testclient import TestClient

from commercial_intelligence.api.main import app


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv(
        "COMMERCIAL_API_KEY",
        "security-test-key",
    )
    return TestClient(app)


def test_public_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200


def test_missing_api_key(client):
    response = client.get("/coverage")
    assert response.status_code == 401


def test_invalid_api_key(client):
    response = client.get(
        "/coverage",
        headers={"X-API-Key": "incorrect"},
    )
    assert response.status_code == 401


def test_valid_api_key(client):
    response = client.get(
        "/openapi.json",
        headers={"X-API-Key": "security-test-key"},
    )
    assert response.status_code == 200


def test_missing_server_key(client, monkeypatch):
    monkeypatch.delenv(
        "COMMERCIAL_API_KEY",
        raising=False,
    )
    response = client.get("/coverage")
    assert response.status_code == 503
