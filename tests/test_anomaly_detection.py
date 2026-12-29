import numpy as np
import pandas as pd

from anomaly_detection import MatrixProfileDetector


def test_anomaly_detection_module_behaviour():
    # Fake profile calculator: deterministic, no STUMPY installation required.
    def fake_profile(values, window_length):
        n = len(values) - window_length + 1
        scores = np.ones(n, dtype=float)
        scores[n // 2] = 20.0
        return scores


    # ---------------------------------------------------------
    # TEST 1 — Detect and represent one event
    # ---------------------------------------------------------
    idx = pd.date_range("2025-01-01", periods=100, freq="h")
    series = pd.Series(np.sin(np.arange(100) / 5), index=idx, name="series")
    detector = MatrixProfileDetector(
        window_length=10,
        threshold_multiplier=2.0,
        profile_function=fake_profile,
    )
    result = detector.detect(series)

    assert len(result.events) == 1
    event = result.events[0]
    assert event.start == idx[45]
    assert event.end == idx[54]
    assert event.timestamp == idx[45]
    assert event.n_windows == 1
    assert event.score == 20.0
    assert result.anomaly_timestamps == {idx[45]}
    print("TEST 1 — Evento detetado e representado: OK")


    # ---------------------------------------------------------
    # TEST 2 — Missing values split the series into segments
    # ---------------------------------------------------------
    with_gap = series.copy()
    with_gap.iloc[40:45] = np.nan
    result_gap = detector.detect(with_gap)

    assert len(result_gap.segments) == 2
    assert result_gap.segments[0].start == idx[0]
    assert result_gap.segments[0].end == idx[39]
    assert result_gap.segments[1].start == idx[45]
    assert result_gap.segments[1].end == idx[-1]
    assert all(
        not (event.start < idx[45] and event.end >= idx[40])
        for event in result_gap.events
    )
    print("TEST 2 — Segmentação em torno de missing values: OK")


    # ---------------------------------------------------------
    # TEST 3 — Short segments are skipped
    # ---------------------------------------------------------
    short = pd.Series(np.arange(15, dtype=float), index=idx[:15])
    short_result = detector.detect(short)
    assert len(short_result.events) == 0
    assert len(short_result.segments) == 0
    print("TEST 3 — Segmentos demasiado curtos: OK")


    # ---------------------------------------------------------
    # TEST 4 — Event mapping options
    # ---------------------------------------------------------
    center_detector = MatrixProfileDetector(
        window_length=10,
        threshold_multiplier=2.0,
        event_mapping="center",
        profile_function=fake_profile,
    )
    center_event = center_detector.detect(series).events[0]
    assert center_event.timestamp == idx[49]

    end_detector = MatrixProfileDetector(
        window_length=10,
        threshold_multiplier=2.0,
        event_mapping="end",
        profile_function=fake_profile,
    )
    end_event = end_detector.detect(series).events[0]
    assert end_event.timestamp == idx[54]
    print("TEST 4 — Mapeamento start/center/end: OK")


    # ---------------------------------------------------------
    # TEST 5 — Consecutive flagged windows are merged
    # ---------------------------------------------------------
    def adjacent_profile(values, window_length):
        n = len(values) - window_length + 1
        scores = np.ones(n, dtype=float)
        scores[20:23] = [10.0, 12.0, 11.0]
        return scores

    merge_detector = MatrixProfileDetector(
        window_length=10,
        threshold_multiplier=2.0,
        profile_function=adjacent_profile,
    )
    merged_result = merge_detector.detect(series)
    assert len(merged_result.events) == 1
    merged_event = merged_result.events[0]
    assert merged_event.start == idx[20]
    assert merged_event.end == idx[31]
    assert merged_event.n_windows == 3
    assert merged_event.score == 12.0
    print("TEST 5 — Janelas sobrepostas agrupadas num evento: OK")


    # ---------------------------------------------------------
    # TEST 6 — Detector is callable by algorithm.py
    # ---------------------------------------------------------
    timestamps = detector(series)
    assert isinstance(timestamps, set)
    assert timestamps == result.anomaly_timestamps
    print("TEST 6 — Interface callable para algorithm.py: OK")


    # ---------------------------------------------------------
    # TEST 7 — Invalid profile output is rejected
    # ---------------------------------------------------------
    def invalid_profile(values, window_length):
        return np.array([1.0, 2.0])

    bad_detector = MatrixProfileDetector(
        window_length=10,
        profile_function=invalid_profile,
    )
    try:
        bad_detector.detect(series)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid profile length should raise ValueError.")
    print("TEST 7 — Validação do perfil: OK")

    print("\nTodos os testes de anomaly_detection.py passaram.")


def test_cluster_size_calibrated_detector_selects_threshold_by_cluster_size():
    def fake_profile(values, window_length):
        n = len(values) - window_length + 1
        scores = np.ones(n, dtype=float)
        scores[n // 2] = 5.0
        return scores

    idx = pd.date_range("2025-01-01", periods=100, freq="h")
    series = pd.Series(np.sin(np.arange(100) / 5), index=idx)

    from anomaly_detection import ClusterSizeCalibratedDetector

    detector = ClusterSizeCalibratedDetector(
        {1: 4.0, 2: 6.0},
        window_length=10,
        profile_function=fake_profile,
    )

    assert detector.threshold_for(1) == 4.0
    assert detector.threshold_for(2) == 6.0
    assert detector.detect_for_cluster_size(series, 1) == {idx[45]}
    assert detector.detect_for_cluster_size(series, 2) == set()

    try:
        detector.threshold_for(3)
    except ValueError:
        pass
    else:
        raise AssertionError("Missing cluster-size threshold should raise ValueError.")
