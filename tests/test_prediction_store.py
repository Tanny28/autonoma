import pytest

from autonoma.serving.prediction_store import PredictionStore


@pytest.fixture
def store(tmp_path):
    database_url = f"sqlite:///{tmp_path / 'predictions.db'}"
    prediction_store = PredictionStore(database_url)

    yield prediction_store

    prediction_store.close()


def test_log_prediction(store):
    store.log_prediction(
        record_index=12,
        features={"temperature": 25, "humidity": 60},
        prediction=1,
        confidence=0.81,
    )

    record = store.get_prediction(12)

    assert record is not None
    assert record["record_index"] == 12
    assert record["prediction"] == 1
    assert record["confidence"] == 0.81
    assert record["true_label"] is None
    assert record["label_received_at"] is None


def test_ingest_label(store):
    store.log_prediction(
        record_index=12,
        features={"temperature": 25},
        prediction=1,
        confidence=0.81,
    )

    result = store.ingest_label(record_index=12, true_label=0)

    assert result is True

    record = store.get_prediction(12)

    assert record["true_label"] == 0
    assert record["label_received_at"] is not None


def test_ingest_label_unknown_record(store):
    result = store.ingest_label(record_index=999, true_label=1)

    assert result is False


def test_label_cannot_be_overwritten(store):
    store.log_prediction(
        record_index=12,
        features={"temperature": 25},
        prediction=1,
        confidence=0.81,
    )

    store.ingest_label(record_index=12, true_label=0)

    result = store.ingest_label(record_index=12, true_label=1)

    assert result is False

    record = store.get_prediction(12)

    assert record["true_label"] == 0
