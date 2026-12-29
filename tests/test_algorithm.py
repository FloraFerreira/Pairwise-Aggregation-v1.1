import numpy as np
import pandas as pd

from algorithm import run_pairwise_aggregation
from anomaly_detection import MatrixProfileDetector


def test_algorithm_module_behaviour():
    n = 120
    index = pd.date_range("2025-01-01", periods=n, freq="h")
    rng = np.random.default_rng(42)


    # A detector with a fixed set of events at the same timestamps in every
    # profile. It isolates the aggregation control flow from detector behavior.
    def fixed_event_detector(profile):
        return {profile.index[20], profile.index[80]}


    # ---------------------------------------------------------
    # TEST 1 — A highly correlated pair is merged
    # ---------------------------------------------------------
    latent = rng.normal(size=n)
    raw = pd.DataFrame(
        {
            "A": latent + rng.normal(scale=0.01, size=n),
            "B": latent + rng.normal(scale=0.01, size=n),
            "C": rng.normal(size=n),
        },
        index=index,
    )
    z = (raw - raw.mean()) / raw.std(ddof=0)

    result = run_pairwise_aggregation(
        z,
        detector=fixed_event_detector,
        correlation_threshold=0.90,
        f1_threshold=0.90,
        min_periods=30,
    )

    assert result.n_initial_series == 3
    assert result.n_final_clusters == 2
    assert len(result.history) == 1
    assert bool(result.history.iloc[0]["accepted"])
    assert result.history.iloc[0]["f1"] == 1.0
    assert np.isclose(result.reduction_ratio, 1 / 3)
    assert sorted(result.final_membership()["cluster_size"].tolist()) == [1, 2]
    print("TEST 1 — Merge aceite e redução calculada: OK")


    # ---------------------------------------------------------
    # TEST 2 — Rejected candidate does not cause an infinite loop
    # ---------------------------------------------------------
    def no_candidate_events(profile):
        # Original profiles are identified by their initial cluster labels.
        # The candidate aggregate is explicitly assigned this name by algorithm.py.
        if profile.name == "candidate_aggregate":
            return set()
        return {profile.index[20], profile.index[80]}

    two_similar = pd.DataFrame(
        {
            "P": np.linspace(-2, 2, n),
            "Q": np.linspace(-2, 2, n) + 1e-4 * np.sin(np.arange(n)),
        },
        index=index,
    )
    two_similar = (two_similar - two_similar.mean()) / two_similar.std(ddof=0)

    rejected = run_pairwise_aggregation(
        two_similar,
        detector=no_candidate_events,
        correlation_threshold=0.90,
        f1_threshold=0.90,
        min_periods=30,
    )

    assert rejected.n_final_clusters == 2
    assert len(rejected.history) == 1
    assert not bool(rejected.history.iloc[0]["accepted"])
    assert rejected.history.iloc[0]["f1"] == 0.0
    print("TEST 2 — Rejeição e terminação correta: OK")


    # ---------------------------------------------------------
    # TEST 3 — Several candidates: reject first, accept next
    # ---------------------------------------------------------
    # A, B and C are correlated; candidate pair order is deterministic.
    # Detector rejects the strongest pair A-B, but allows A-C and B-C.
    def selective_detector(profile):
        if profile.name == "candidate_aggregate":
            # Distinguish the A+B candidate by its larger scale/variance.
            if profile.std() > 2.0:
                return set()
        return {profile.index[20], profile.index[80]}

    # Construct three near-identical profiles; the top-ranked pair is rejected
    # based on candidate scale, then the next candidate is accepted.
    base = np.sin(np.arange(n) / 8) + 0.2 * np.cos(np.arange(n) / 3)
    three = pd.DataFrame(
        {
            "A": base,
            "B": base + 0.002 * np.sin(np.arange(n)),
            "C": base + 0.01 * np.cos(np.arange(n) / 5),
        },
        index=index,
    )
    three = (three - three.mean()) / three.std(ddof=0)

    # Use a detector that rejects only the first candidate encountered.
    attempts = {"candidate": 0}
    def reject_first_candidate(profile):
        if profile.name == "candidate_aggregate":
            attempts["candidate"] += 1
            if attempts["candidate"] == 1:
                return set()
        return {profile.index[20], profile.index[80]}

    multi = run_pairwise_aggregation(
        three,
        detector=reject_first_candidate,
        correlation_threshold=0.90,
        f1_threshold=0.90,
        min_periods=30,
    )
    assert len(multi.history) >= 2
    assert not bool(multi.history.iloc[0]["accepted"])
    assert bool(multi.history.iloc[1]["accepted"])
    assert multi.n_final_clusters <= 2
    print("TEST 3 — Próximo par avaliado após rejeição: OK")


    # ---------------------------------------------------------
    # TEST 4 — No candidate pairs above the correlation threshold
    # ---------------------------------------------------------
    independent = pd.DataFrame(
        {
            "X": rng.normal(size=n),
            "Y": rng.normal(size=n),
            "Z": rng.normal(size=n),
        },
        index=index,
    )
    independent = (independent - independent.mean()) / independent.std(ddof=0)

    no_merge = run_pairwise_aggregation(
        independent,
        detector=fixed_event_detector,
        correlation_threshold=0.99,
        f1_threshold=0.90,
        min_periods=30,
    )
    assert no_merge.n_final_clusters == 3
    assert no_merge.history.empty
    print("TEST 4 — Paragem sem candidatos: OK")


    # ---------------------------------------------------------
    # TEST 5 — Detector timestamp validation
    # ---------------------------------------------------------
    def invalid_detector(profile):
        return {pd.Timestamp("2030-01-01")}

    try:
        run_pairwise_aggregation(
            z[["A", "B"]],
            detector=invalid_detector,
            correlation_threshold=0.90,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Out-of-index timestamps must raise ValueError.")
    print("TEST 5 — Validação de timestamps do detetor: OK")


    # ---------------------------------------------------------
    # TEST 6 — Final anomaly sets and membership are consistent
    # ---------------------------------------------------------
    assert set(result.cluster_reference_anomalies) == set(result.clusters.clusters)
    assert set(result.cluster_detected_anomalies) == set(result.clusters.clusters)
    assert sum(result.final_membership()["cluster_size"]) == result.n_initial_series
    print("TEST 6 — Consistência dos resultados finais: OK")

    print("\nTodos os testes de algorithm.py passaram.")


    # ---------------------------------------------------------
    # TEST 7 — Integration with MatrixProfileDetector interface
    # ---------------------------------------------------------
    def deterministic_profile(values, window_length):
        n_profile = len(values) - window_length + 1
        scores = np.ones(n_profile, dtype=float)
        scores[n_profile // 3] = 15.0
        return scores

    mp_detector = MatrixProfileDetector(
        window_length=12,
        threshold_multiplier=2.0,
        event_mapping="start",
        profile_function=deterministic_profile,
    )

    integration = run_pairwise_aggregation(
        z[["A", "B"]],
        detector=mp_detector,
        correlation_threshold=0.90,
        f1_threshold=0.90,
        min_periods=30,
    )
    assert integration.n_final_clusters == 1
    assert len(integration.history) == 1
    assert bool(integration.history.iloc[0]["accepted"])
    print("TEST 7 — Integração com MatrixProfileDetector: OK")


def test_algorithm_passes_cluster_size_to_calibrated_detector():
    n = 120
    index = pd.date_range("2025-01-01", periods=n, freq="h")
    latent = np.sin(np.arange(n) / 8) + 0.2 * np.cos(np.arange(n) / 3)
    raw = pd.DataFrame({
        "A": latent,
        "B": latent + 0.002 * np.sin(np.arange(n)),
    }, index=index)
    z = (raw - raw.mean()) / raw.std(ddof=0)

    class RecordingDetector:
        def __init__(self):
            self.sizes = []

        def __call__(self, profile):
            return {index[20], index[80]}

        def detect_for_cluster_size(self, profile, cluster_size):
            self.sizes.append(cluster_size)
            return {index[20], index[80]}

    detector = RecordingDetector()
    result = run_pairwise_aggregation(
        z,
        detector=detector,
        correlation_threshold=0.90,
        f1_threshold=0.90,
        min_periods=30,
    )

    assert result.n_final_clusters == 1
    assert 1 in detector.sizes
    assert 2 in detector.sizes


def test_algorithm_enforces_max_cluster_size():
    n = 120
    index = pd.date_range("2025-01-01", periods=n, freq="h")
    latent = np.sin(np.arange(n) / 8) + 0.2 * np.cos(np.arange(n) / 3)
    raw = pd.DataFrame({
        "A": latent,
        "B": latent + 0.001 * np.sin(np.arange(n)),
        "C": latent + 0.002 * np.cos(np.arange(n) / 5),
    }, index=index)
    z = (raw - raw.mean()) / raw.std(ddof=0)

    def fixed_detector(profile):
        return {index[20], index[80]}

    result = run_pairwise_aggregation(
        z,
        detector=fixed_detector,
        correlation_threshold=0.90,
        f1_threshold=0.90,
        min_periods=30,
        max_cluster_size=2,
    )
    assert result.final_membership()["cluster_size"].max() <= 2
    assert result.n_final_clusters >= 2
