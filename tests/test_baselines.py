import numpy as np
import pandas as pd

from baselines import (
    hierarchical_clustering_baseline,
    random_aggregation_baseline,
)


def test_baselines_module_behaviour():
    rng = np.random.default_rng(2026)
    n_obs = 180
    idx = pd.date_range("2025-01-01", periods=n_obs, freq="h")
    latent_a = rng.normal(size=n_obs)
    latent_b = rng.normal(size=n_obs)

    raw = pd.DataFrame(
        {
            "A1": latent_a + rng.normal(scale=0.03, size=n_obs),
            "A2": latent_a + rng.normal(scale=0.03, size=n_obs),
            "B1": latent_b + rng.normal(scale=0.03, size=n_obs),
            "B2": latent_b + rng.normal(scale=0.03, size=n_obs),
            "C": rng.normal(size=n_obs),
        },
        index=idx,
    )
    z = (raw - raw.mean()) / raw.std(ddof=0)


    def fixed_detector(profile):
        return {profile.index[30], profile.index[100]}


    # ---------------------------------------------------------
    # TEST 1 — HC returns exactly the requested number of clusters
    # ---------------------------------------------------------
    hc = hierarchical_clustering_baseline(
        z,
        n_clusters=3,
        linkage="average",
        detector=fixed_detector,
    )
    assert hc.n_initial_series == 5
    assert hc.n_final_clusters == 3
    assert hc.clusters.n_clusters == 3
    assert sum(hc.final_membership()["cluster_size"]) == 5
    assert len(hc.anomaly_metrics) == 3
    assert np.allclose(hc.anomaly_metrics["f1"], 1.0)
    print("TEST 1 — HC: número exato de clusters e métricas: OK")


    # ---------------------------------------------------------
    # TEST 2 — HC supports alternative linkage methods
    # ---------------------------------------------------------
    for method in ["single", "complete", "average", "weighted"]:
        result = hierarchical_clustering_baseline(
            z,
            n_clusters=2,
            linkage=method,
        )
        assert result.n_final_clusters == 2
        assert result.linkage == method
    print("TEST 2 — HC: critérios de ligação: OK")


    # ---------------------------------------------------------
    # TEST 3 — Random aggregation reaches exact target
    # ---------------------------------------------------------
    rand = random_aggregation_baseline(
        z,
        n_clusters=2,
        random_state=17,
        detector=fixed_detector,
    )
    assert rand.n_final_clusters == 2
    assert len(rand.history) == 3  # 5 initial clusters -> 2 final clusters
    assert sum(rand.final_membership()["cluster_size"]) == 5
    assert len(rand.anomaly_metrics) == 2
    assert np.allclose(rand.anomaly_metrics["f1"], 1.0)
    print("TEST 3 — Random aggregation: redução exata e métricas: OK")


    # ---------------------------------------------------------
    # TEST 4 — Random seed gives reproducible results
    # ---------------------------------------------------------
    rand_2 = random_aggregation_baseline(
        z,
        n_clusters=2,
        random_state=17,
    )
    assert rand.final_membership()["members"].tolist() == (
        rand_2.final_membership()["members"].tolist()
    )
    print("TEST 4 — Random aggregation: reprodutibilidade: OK")


    # ---------------------------------------------------------
    # TEST 5 — Missing values propagate conservatively
    # ---------------------------------------------------------
    z_missing = z.copy()
    z_missing.iloc[10, 0] = np.nan
    rand_missing = random_aggregation_baseline(
        z_missing,
        n_clusters=4,
        random_state=3,
    )
    assert rand_missing.n_final_clusters == 4
    # Every aggregate containing A1 must be missing at this timestamp.
    for cluster in rand_missing.clusters.clusters.values():
        if "A1" in cluster.members:
            assert pd.isna(cluster.profile.iloc[10])
    print("TEST 5 — Propagação de missing values: OK")


    # ---------------------------------------------------------
    # TEST 6 — Invalid inputs and targets
    # ---------------------------------------------------------
    for target in [0, 6, 1.5]:
        try:
            random_aggregation_baseline(z, n_clusters=target, random_state=1)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid target should fail: {target}")

    try:
        hierarchical_clustering_baseline(z, n_clusters=2, linkage="ward")
    except ValueError:
        pass
    else:
        raise AssertionError("Unsupported linkage should fail.")
    print("TEST 6 — Validação de parâmetros: OK")


    # ---------------------------------------------------------
    # TEST 7 — Single series edge case
    # ---------------------------------------------------------
    single = z[["A1"]]
    single_result = hierarchical_clustering_baseline(
        single,
        n_clusters=1,
        detector=fixed_detector,
    )
    assert single_result.n_final_clusters == 1
    assert len(single_result.anomaly_metrics) == 1
    print("TEST 7 — Single-series case: OK")

    print("\nTodos os testes de baselines.py passaram.")
