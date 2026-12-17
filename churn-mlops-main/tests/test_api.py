import pytest
from fastapi.testclient import TestClient

from app.main import app

CUSTOMER = {"age": 30, "gender": "F", "tenure": 5, "monthly_charges": 80.0}


@pytest.fixture
def client(small_model):
    app.state.bundle = {"model": small_model, "threshold": 0.5}
    yield TestClient(app)
    app.state.bundle = None


def test_health(client):
    assert client.get("/health").status_code == 200


def test_predict(client):
    response = client.post("/predict", json=CUSTOMER)
    assert response.status_code == 200
    assert 0 <= response.json()["churn_probability"] <= 1


def test_predict_rejects_invalid_age(client):
    response = client.post("/predict", json={**CUSTOMER, "age": 5})
    assert response.status_code == 422


def test_metrics(client):
    client.post("/predict", json=CUSTOMER)
    assert "churn_predictions_total" in client.get("/metrics").text


def test_health_without_model():
    app.state.bundle = None
    assert TestClient(app).get("/health").status_code == 503
