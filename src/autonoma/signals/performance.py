"""Performance signals (O1): measure model performance over labelled windows."""

from collections.abc import Sequence
from typing import Any

from sklearn.metrics import accuracy_score, f1_score

from autonoma.core.bundle import PerformanceSignals


def _labelled(records: Sequence[dict[str, Any]]) -> tuple[list[Any], list[Any]]:
    """Extract actual and predicted labels from records with available labels."""
    actual = []
    predicted = []

    for record in records:
        if record.get("label") is None:
            continue
        if record.get("prediction") is None:
            continue

        actual.append(record["label"])
        predicted.append(record["prediction"])

    return actual, predicted


def _metrics(
    records: Sequence[dict[str, Any]],
) -> tuple[int, float, float] | None:
    """Compute labelled count, accuracy and F1 for a window."""
    actual, predicted = _labelled(records)

    if not actual:
        return None

    return (
        len(actual),
        float(accuracy_score(actual, predicted)),
        float(f1_score(actual, predicted, average="weighted", zero_division=0)),
    )


def performance_signals(
    reference: Sequence[dict[str, Any]],
    current: Sequence[dict[str, Any]],
) -> PerformanceSignals:
    """Compute rolling accuracy, F1, and deltas between two labelled windows."""
    reference_metrics = _metrics(reference)
    current_metrics = _metrics(current)

    if current_metrics is None:
        return PerformanceSignals(labels_available=0)

    labels_available, accuracy, f1 = current_metrics

    if reference_metrics is None:
        return PerformanceSignals(
            labels_available=labels_available,
            accuracy=accuracy,
            f1=f1,
        )

    _, reference_accuracy, reference_f1 = reference_metrics

    return PerformanceSignals(
        labels_available=labels_available,
        accuracy=accuracy,
        f1=f1,
        accuracy_delta=accuracy - reference_accuracy,
        f1_delta=f1 - reference_f1,
    )
