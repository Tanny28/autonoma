from autonoma.signals.performance import performance_signals


def test_performance_drop_detected():
    reference = [
        {"label": 0, "prediction": 0},
        {"label": 1, "prediction": 1},
        {"label": 0, "prediction": 0},
        {"label": 1, "prediction": 1},
    ]

    current = [
        {"label": 0, "prediction": 0},
        {"label": 1, "prediction": 0},
        {"label": 0, "prediction": 1},
        {"label": 1, "prediction": 0},
    ]

    result = performance_signals(reference, current)

    assert result.labels_available == 4
    assert result.accuracy == 0.25
    assert result.accuracy_delta == -0.75
    assert result.f1 < 1.0
    assert result.f1_delta < 0.0


def test_performance_unchanged():
    window = [
        {"label": 0, "prediction": 0},
        {"label": 1, "prediction": 1},
        {"label": 0, "prediction": 0},
        {"label": 1, "prediction": 1},
    ]

    result = performance_signals(window, window)

    assert result.accuracy == 1.0
    assert result.f1 == 1.0
    assert result.accuracy_delta == 0.0
    assert result.f1_delta == 0.0


def test_no_current_labels():
    reference = [
        {"label": 0, "prediction": 0},
        {"label": 1, "prediction": 1},
    ]

    current = [
        {"label": None, "prediction": 0},
        {"label": None, "prediction": 1},
    ]

    result = performance_signals(reference, current)

    assert result.labels_available == 0
    assert result.accuracy is None
    assert result.f1 is None
    assert result.accuracy_delta is None
    assert result.f1_delta is None


def test_no_reference_labels():
    reference = [
        {"label": None, "prediction": 0},
        {"label": None, "prediction": 1},
    ]

    current = [
        {"label": 0, "prediction": 0},
        {"label": 1, "prediction": 1},
    ]

    result = performance_signals(reference, current)

    assert result.labels_available == 2
    assert result.accuracy == 1.0
    assert result.f1 == 1.0
    assert result.accuracy_delta is None
    assert result.f1_delta is None
