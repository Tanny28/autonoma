import threading

from fastapi import FastAPI
from fastapi.testclient import TestClient

from autonoma.core.config import settings
from autonoma.serving.predict import router


class FakeModel:
    def predict(self, features):
        return [1]

    def predict_proba(self, features):
        return [[0.2, 0.8]]


class FakePredictionStore:
    def __init__(self):
        self.logged_predictions = []
        self.ingested_labels = []
        self.ingestion_event = threading.Event()

    def log_prediction(
        self,
        record_index,
        features,
        prediction,
        confidence,
    ):
        self.logged_predictions.append(
            {
                "record_index": record_index,
                "features": features,
                "prediction": prediction,
                "confidence": confidence,
            }
        )

    def get_prediction(self, record_index):
        return {"record_index": record_index}

    def ingest_label(self, record_index, true_label):
        self.ingested_labels.append(
            {
                "record_index": record_index,
                "true_label": true_label,
            }
        )
        self.ingestion_event.set()
        return True


def create_test_app():
    app = FastAPI()
    app.include_router(router)

    app.state.model = FakeModel()
    app.state.prediction_store = FakePredictionStore()
    app.state.label_tasks = set()

    return app


def test_predict_logs_prediction():
    app = create_test_app()

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={
                "record_index": 12,
                "features": {
                    "nswprice": 0.056,
                    "nswdemand": 6400,
                },
            },
        )

    assert response.status_code == 200

    data = response.json()

    assert data["prediction"] == 1
    assert data["confidence"] == 0.8
    assert data["model_version"] == "AutonomaElec2@champion"

    store = app.state.prediction_store

    assert len(store.logged_predictions) == 1

    logged = store.logged_predictions[0]

    assert logged["record_index"] == 12
    assert logged["features"]["nswprice"] == 0.056
    assert logged["prediction"] == 1
    assert logged["confidence"] == 0.8


def test_label_is_ingested_after_configured_delay(monkeypatch):
    app = create_test_app()

    monkeypatch.setattr(
        settings,
        "label_delay_seconds",
        0.15,
    )

    with TestClient(app) as client:
        response = client.post(
            "/label",
            json={
                "record_index": 12,
                "true_label": 0,
            },
        )

        assert response.status_code == 200

        data = response.json()

        assert data["status"] == "label scheduled"
        assert data["record_index"] == 12
        assert data["delay_seconds"] == 0.15

        store = app.state.prediction_store

        assert not store.ingestion_event.wait(timeout=0.03)
        assert store.ingested_labels == []

        assert store.ingestion_event.wait(timeout=1.0)

        assert store.ingested_labels == [
            {
                "record_index": 12,
                "true_label": 0,
            }
        ]


def test_label_returns_404_for_unknown_prediction():
    app = create_test_app()

    class EmptyPredictionStore(FakePredictionStore):
        def get_prediction(self, record_index):
            return None

    app.state.prediction_store = EmptyPredictionStore()

    with TestClient(app) as client:
        response = client.post(
            "/label",
            json={
                "record_index": 999,
                "true_label": 1,
            },
        )

    assert response.status_code == 404
    assert "No prediction found" in response.json()["detail"]
