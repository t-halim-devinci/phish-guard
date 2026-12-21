import pytest
from fastapi.testclient import TestClient

from phishguard.api.main import app


@pytest.fixture
def client():
    # "with" runs the lifespan, so the model is loaded like in production
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_returns_the_contract(client):
    response = client.post("/predict", json={"url": "http://paypal-verify.com/login"})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"is_phishing", "probability", "model_version"}
    assert isinstance(body["is_phishing"], bool)
    assert 0.0 <= body["probability"] <= 1.0
