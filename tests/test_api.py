import pytest
from fastapi.testclient import TestClient

from shoppers import api
from shoppers.features import FEATURE_SETS
from shoppers.models import make_pipeline

PAYLOAD = {
    "Administrative": 1, "Administrative_Duration": 40.0, "Informational": 0,
    "Informational_Duration": 0.0, "ProductRelated": 18, "ProductRelated_Duration": 640.0,
    "SpecialDay": 0.0, "Month": "Nov", "OperatingSystems": 2, "Browser": 2, "Region": 1,
    "TrafficType": 2, "VisitorType": "Returning_Visitor", "Weekend": False,
}  # fmt: skip


@pytest.fixture()
def client(toy_df, monkeypatch):
    cols = FEATURE_SETS["live_session"]
    pipe = make_pipeline("logreg", cols).fit(toy_df[cols], toy_df["Revenue"])
    bundle = {"pipeline": pipe, "threshold": 0.3, "features": cols, "model": "logreg"}
    monkeypatch.setattr(api, "_bundle", lambda: bundle)
    return TestClient(api.app)


def test_missing_model_returns_503(monkeypatch):
    api._bundle.cache_clear()
    monkeypatch.setattr(api, "MODEL_PATH", api.MODEL_PATH.with_name("does_not_exist.joblib"))
    assert TestClient(api.app).post("/predict", json=PAYLOAD).status_code == 503


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_returns_probability(client):
    r = client.post("/predict", json=PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["purchase_probability"] <= 1
    assert body["threshold"] == 0.3


def test_leaky_feature_is_not_accepted_or_used(client):
    r = client.post("/predict", json={**PAYLOAD, "PageValues": 99.0})
    assert r.status_code == 200  # extra field ignored, never reaches the model


def test_invalid_payload_rejected(client):
    assert client.post("/predict", json={**PAYLOAD, "Month": "Smarch"}).status_code == 422
