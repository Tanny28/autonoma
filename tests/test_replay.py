import csv

from autonoma.injection.replay import replay_csv


class FakeResponse:
    def raise_for_status(self):
        pass

    def json(self):
        return {
            "prediction": 1,
            "confidence": 0.85,
            "model_version": "test-model",
        }


class FakeClient:
    calls = []

    def __init__(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def post(self, url, json):
        FakeClient.calls.append((url, json))
        return FakeResponse()


def test_replay_skips_first_30_percent_and_preserves_order(
    tmp_path,
    monkeypatch,
):
    dataset = tmp_path / "sample.csv"

    with dataset.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["feature_a", "feature_b", "target"],
        )
        writer.writeheader()

        for index in range(10):
            writer.writerow(
                {
                    "feature_a": index,
                    "feature_b": index + 10,
                    "target": index % 2,
                }
            )

    FakeClient.calls = []

    monkeypatch.setattr(
        "autonoma.injection.replay.httpx.Client",
        lambda timeout: FakeClient(),
    )

    replayed = replay_csv(
        input_path=dataset,
        endpoint_url="http://test/predict",
        start_fraction=0.30,
        target_column="target",
    )

    assert replayed == 7

    predict_calls = [
        call for call in FakeClient.calls
        if call[0] == "http://test/predict"
    ]

    label_calls = [
        call for call in FakeClient.calls
        if call[0] == "http://test/label"
    ]

    assert len(predict_calls) == 7
    assert len(label_calls) == 7
    assert len(FakeClient.calls) == 14

    # The first 30% (indices 0, 1, 2) must be skipped.
    expected_indices = list(range(3, 10))

    predict_indices = [
        payload["record_index"]
        for _, payload in predict_calls
    ]

    label_indices = [
        payload["record_index"]
        for _, payload in label_calls
    ]

    assert predict_indices == expected_indices
    assert label_indices == expected_indices

    # Verify prediction feature payloads.
    for index, (_, payload) in zip(
        expected_indices,
        predict_calls,
        strict=True,
    ):
        assert payload["features"] == {
            "feature_a": index,
            "feature_b": index + 10,
        }

    # Verify that the target is sent separately to /label.
    for index, (_, payload) in zip(
        expected_indices,
        label_calls,
        strict=True,
    ):
        assert payload == {
            "record_index": index,
            "true_label": index % 2,
        }


def test_replay_writes_prediction_log(tmp_path, monkeypatch):
    dataset = tmp_path / "sample.csv"
    output = tmp_path / "predictions.jsonl"

    with dataset.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["feature_a", "target"],
        )
        writer.writeheader()

        for index in range(5):
            writer.writerow(
                {
                    "feature_a": index,
                    "target": index % 2,
                }
            )

    FakeClient.calls = []

    monkeypatch.setattr(
        "autonoma.injection.replay.httpx.Client",
        lambda timeout: FakeClient(),
    )

    replayed = replay_csv(
        input_path=dataset,
        endpoint_url="http://test/predict",
        start_fraction=0.0,
        target_column="target",
        output_path=output,
    )

    assert replayed == 5
    assert output.exists()

    lines = output.read_text(encoding="utf-8").splitlines()

    assert len(lines) == 5
    assert '"prediction": 1' in lines[0]
    assert '"confidence": 0.85' in lines[0]
    assert '"model_version": "test-model"' in lines[0]
