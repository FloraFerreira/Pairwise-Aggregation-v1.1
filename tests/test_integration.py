"""End-to-end integration tests for the Pairwise Aggregation pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from anomaly_detection import MatrixProfileDetector
from config import default_config
from evaluation import run_experiment_suite, save_experiment_results
from preprocessing import preprocess_collection


class DeterministicTestDetector:
    """Small deterministic detector for integration tests; not a scientific detector."""

    def __init__(self, event_positions=(20, 50)):
        self.event_positions = tuple(event_positions)

    def __call__(self, series: pd.Series):
        return {
            series.index[position]
            for position in self.event_positions
            if position < len(series) and pd.notna(series.iloc[position])
        }


@pytest.fixture
def synthetic_collection():
    rng = np.random.default_rng(20261211)
    index = pd.date_range("2025-01-01", periods=100, freq="h")
    latent = rng.normal(size=len(index))
    frame = pd.DataFrame(
        {
            "series_A": latent + rng.normal(0, 0.02, len(index)),
            "series_B": latent + rng.normal(0, 0.02, len(index)),
            "series_C": rng.normal(size=len(index)),
            "series_D": rng.normal(size=len(index)),
        },
        index=index,
    )
    # Explicit, independently known injected anomaly locations.
    labels = {
        "series_A": {index[20], index[50]},
        "series_B": {index[20], index[60]},
        "series_C": {index[70]},
        "series_D": set(),
    }
    return frame, labels


def test_end_to_end_preprocess_pairwise_baselines_evaluation(synthetic_collection):
    raw, injected_labels = synthetic_collection
    config = default_config()
    prep = preprocess_collection(
        raw,
        join=config.preprocessing.join,
        min_observations=config.preprocessing.min_observations,
        ddof=config.preprocessing.zscore_ddof,
        constant_tol=config.preprocessing.constant_tolerance,
    )

    assert prep.normalized.shape == raw.shape
    assert np.allclose(
        prep.normalized.mean(skipna=True).to_numpy(),
        0.0,
        atol=1e-10,
    )

    detector = DeterministicTestDetector()
    results = run_experiment_suite(
        prep.normalized,
        injected_labels,
        detector=detector,
        correlation_threshold=0.80,
        f1_threshold=config.pairwise.f1_threshold,
        linkage_methods=("average", "complete"),
        random_seeds=(11, 22, 33),
        min_periods=config.experiment.min_periods,
        tolerance_steps=config.evaluation.tolerance_steps,
    )

    target_k = results.pairwise_result.n_final_clusters
    assert set(results.runs["n_final_clusters"]) == {target_k}
    assert results.summary["n_runs"].sum() == len(results.runs)
    assert results.pairwise_result.n_initial_series == raw.shape[1]
    assert set(results.cluster_details["method"]) == {
        "pairwise_aggregation",
        "hierarchical_clustering",
        "random_aggregation",
    }


def test_full_experiment_exports_reproducible_tables(
    synthetic_collection, tmp_path
):
    raw, injected_labels = synthetic_collection
    prep = preprocess_collection(raw)
    results = run_experiment_suite(
        prep.normalized,
        injected_labels,
        detector=DeterministicTestDetector(),
        correlation_threshold=0.80,
        f1_threshold=0.90,
        linkage_methods=("average",),
        random_seeds=(5, 6),
        min_periods=3,
    )

    paths = save_experiment_results(results, str(tmp_path), prefix="integration")
    assert set(paths) == {
        "runs", "cluster_details", "summary",
        "pairwise_history", "pairwise_membership"
    }
    for path in paths.values():
        assert (tmp_path / path.split("/")[-1]).exists()

    saved_summary = pd.read_csv(paths["summary"])
    assert "method" in saved_summary.columns
    assert "micro_f1_mean" in saved_summary.columns


def test_detector_configuration_constructs_matrix_profile_detector():
    config = default_config()
    detector = MatrixProfileDetector(**config.detector.to_kwargs())
    assert detector.window_length == config.detector.window_length
    assert detector.threshold_multiplier == config.detector.threshold_multiplier
    assert detector.event_mapping == config.detector.event_mapping


def test_pairwise_algorithm_api_does_not_accept_external_injected_labels():
    """Injected ground-truth labels belong to external evaluation, not the algorithm."""
    import inspect
    from algorithm import run_pairwise_aggregation

    parameters = inspect.signature(run_pairwise_aggregation).parameters
    assert "injected_labels" not in parameters
    assert "ground_truth" not in parameters
