import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from cobot.api.main import Predictor, create_app
from cobot.config import load_config
from cobot.data import SENSORS
from cobot.features import make_feature_pipeline

THRESHOLD = 0.3


def synthetic_readings(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(size=(n, len(SENSORS))), columns=SENSORS)


@pytest.fixture(scope="module")
def predictor() -> Predictor:
    """A real features + model pipeline, trained on noise: enough to test the plumbing."""
    readings = synthetic_readings(200).assign(session_id=0)
    features = make_feature_pipeline(**load_config().features.model_dump())
    X = features.fit_transform(readings)
    y = pd.Series(np.arange(len(X)) % 2)
    model = RandomForestClassifier(n_estimators=10, random_state=0).fit(X, y)
    return Predictor(
        "cobot-protective-stop", "7", THRESHOLD, Pipeline([("f", features), ("m", model)])
    )


@pytest.fixture
def client(predictor):
    with TestClient(create_app(lambda: predictor)) as client:
        yield client


@pytest.fixture
def unloaded_client():
    def failing_loader() -> Predictor:
        raise RuntimeError("no champion yet")

    with TestClient(create_app(failing_loader)) as client:
        yield client


def payload(n: int) -> dict:
    return {"readings": synthetic_readings(n, seed=1).to_dict("records")}


def test_health_reports_the_loaded_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model": "cobot-protective-stop",
        "model_version": "7",
    }


def test_predict_returns_a_probability_and_an_alert(client, predictor):
    response = client.post("/predict", json=payload(40))
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["probability"] <= 1
    assert body["alert"] == (body["probability"] >= THRESHOLD)
    assert body["threshold"] == THRESHOLD
    assert body["model_version"] == "7"


def test_predict_scores_the_last_reading(client, predictor):
    readings = synthetic_readings(40, seed=2)
    expected = predictor.pipeline.predict_proba(readings.assign(session_id=0))[-1, 1]
    response = client.post("/predict", json={"readings": readings.to_dict("records")})
    assert response.json()["probability"] == pytest.approx(expected)


def test_predict_accepts_a_single_reading(client):
    assert client.post("/predict", json=payload(1)).status_code == 200


@pytest.mark.parametrize(
    "body",
    [
        {"readings": []},
        {},
        {"readings": [{"current_j0": 1.0}]},
    ],
    ids=["empty", "missing", "incomplete"],
)
def test_invalid_requests_are_rejected(client, body):
    assert client.post("/predict", json=body).status_code == 422


def test_service_reports_unavailable_without_a_model(unloaded_client):
    assert unloaded_client.get("/health").status_code == 503
    assert unloaded_client.post("/predict", json=payload(5)).status_code == 503
