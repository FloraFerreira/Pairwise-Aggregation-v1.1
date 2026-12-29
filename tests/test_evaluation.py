import numpy as np
import pandas as pd

from algorithm import run_pairwise_aggregation
from baselines import random_aggregation_baseline
from evaluation import (
    evaluate_partition,
    run_experiment_suite,
    save_experiment_results,
)


def test_evaluation_module_behaviour():
    rng = np.random.default_rng(99)
    n = 100
    idx = pd.date_range("2025-01-01", periods=n, freq="h")
    latent = rng.normal(size=n)
    raw = pd.DataFrame(
        {
            "A": latent + rng.normal(scale=0.01, size=n),
            "B": latent + rng.normal(scale=0.01, size=n),
            "C": rng.normal(size=n),
        },
        index=idx,
    )
    z = (raw - raw.mean()) / raw.std(ddof=0)

    injected = {
        "A": {idx[20], idx[50]},
        "B": {idx[20], idx[60]},
        "C": {idx[70]},
    }


    def fixed_detector(profile):
        # Deterministic detector for unit tests. It deliberately does not inspect
        # injected labels, preserving independence between algorithm and labels.
        return {profile.index[20], profile.index[50]}


    # ---------------------------------------------------------
    # TEST 1 — External metrics are calculated against injected labels
    # ---------------------------------------------------------
    pa = run_pairwise_aggregation(
        z,
        detector=fixed_detector,
        correlation_threshold=0.90,
        f1_threshold=0.90,
        min_periods=20,
    )
    evaluation = evaluate_partition(
        pa,
        injected,
        detector=fixed_detector,
        time_index=idx,
    )
    assert evaluation.summary["n_final_clusters"] == pa.n_final_clusters
    assert "micro_f1" in evaluation.summary
    assert len(evaluation.cluster_metrics) == pa.n_final_clusters
    assert evaluation.summary["tp"] + evaluation.summary["fn"] >= 0
    print("TEST 1 — Avaliação externa contra labels injetadas: OK")


    # ---------------------------------------------------------
    # TEST 2 — Micro metrics use summed TP/FP/FN
    # ---------------------------------------------------------
    details = evaluation.cluster_metrics
    tp, fp, fn = details["tp"].sum(), details["fp"].sum(), details["fn"].sum()
    expected_p = tp / (tp + fp) if tp + fp else (
        1.0 if tp + fp + fn == 0 else 0.0
    )
    expected_r = tp / (tp + fn) if tp + fn else (
        1.0 if tp + fp + fn == 0 else 0.0
    )
    assert np.isclose(evaluation.summary["micro_precision"], expected_p)
    assert np.isclose(evaluation.summary["micro_recall"], expected_r)
    print("TEST 2 — Cálculo das métricas micro: OK")


    # ---------------------------------------------------------
    # TEST 3 — Fair target cluster count for all methods
    # ---------------------------------------------------------
    suite = run_experiment_suite(
        z,
        injected,
        detector=fixed_detector,
        correlation_threshold=0.90,
        f1_threshold=0.90,
        linkage_methods=("average", "complete"),
        random_seeds=(1, 2, 3),
        min_periods=20,
    )
    target = suite.pairwise_result.n_final_clusters
    assert set(suite.runs["n_final_clusters"]) == {target}
    assert len(suite.runs) == 1 + 2 + 3
    assert set(suite.summary["method"]) == {
        "pairwise_aggregation",
        "hierarchical_average",
        "hierarchical_complete",
        "random_aggregation",
    }
    print("TEST 3 — Comparação à mesma redução: OK")


    # ---------------------------------------------------------
    # TEST 4 — Random repetitions and summary statistics
    # ---------------------------------------------------------
    random_runs = suite.runs[suite.runs["method"] == "random_aggregation"]
    assert len(random_runs) == 3
    assert suite.summary.loc[
        suite.summary["method"] == "random_aggregation", "n_runs"
    ].iloc[0] == 3
    assert "micro_f1_mean" in suite.summary.columns
    assert "micro_f1_std" in suite.summary.columns
    print("TEST 4 — Repetitions and mean/standard deviation: OK")


    # ---------------------------------------------------------
    # TEST 5 — Label validation
    # ---------------------------------------------------------
    try:
        evaluate_partition(
            pa,
            {"A": set(), "B": set()},
            detector=fixed_detector,
            time_index=idx,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Missing labels for a series should raise ValueError.")
    print("TEST 5 — Validação de labels: OK")


    # ---------------------------------------------------------
    # TEST 6 — CSV export
    # ---------------------------------------------------------
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        paths = save_experiment_results(suite, tmp, prefix="test")
        assert len(paths) == 5
        assert all(Path(path).exists() for path in paths.values())
    print("TEST 6 — Exportação dos resultados: OK")

    print("\nTodos os testes de evaluation.py passaram.")
