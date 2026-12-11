import pickle

import pytest
from fastapi.testclient import TestClient

from api import main as api_main

VALID = {
    "latitude": 51.5074, "longitude": -0.1278, "accommodates": 2,
    "bedrooms": 1, "beds": 1,
    "neighbourhood_cleansed": "Westminster", "room_type": "Entire home/apt",
}


@pytest.fixture
def client(fitted_pipeline, tmp_path, monkeypatch):
    model_path = tmp_path / "model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(fitted_pipeline, f)
    monkeypatch.setattr(api_main, "MODEL_PATH", str(model_path))
    with TestClient(api_main.app) as c:  # with запускает lifespan, то есть загрузку модели
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_returns_price(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    assert isinstance(r.json()["price"], float)


def test_predict_without_optional_fields(client):
    payload = {k: v for k, v in VALID.items() if k not in ("bedrooms", "beds")}
    r = client.post("/predict", json=payload)
    assert r.status_code == 200


def test_predict_missing_required_field(client):
    payload = {k: v for k, v in VALID.items() if k != "room_type"}
    r = client.post("/predict", json=payload)
    assert r.status_code == 422
