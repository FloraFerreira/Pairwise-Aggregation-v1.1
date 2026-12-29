import numpy as np
import pandas as pd

from aggregation import (
    aggregate_profiles,
    initialize_clusters,
)


def test_aggregation_module_behaviour():
    # ---------------------------------------------------------
    # TEST 1 — Initialize clusters
    # ---------------------------------------------------------
    index = pd.date_range("2025-01-01", periods=5, freq="h")
    Z = pd.DataFrame(
        {
            "series_A": [-1.0, 0.0, 1.0, 0.5, -0.5],
            "series_B": [-0.5, 0.5, 1.5, 0.0, -1.5],
            "series_C": [1.0, -1.0, 0.0, 1.0, -1.0],
        },
        index=index,
    )

    clusters = initialize_clusters(Z)
    assert clusters.n_clusters == 3
    assert clusters.n_original_series == 3
    assert clusters.get("C0001").members == ("series_A",)
    assert clusters.get("C0001").profile.equals(Z["series_A"])
    print("TEST 1 — Inicialização: OK")

    # ---------------------------------------------------------
    # TEST 2 — Sum without re-standardization
    # ---------------------------------------------------------
    merged = clusters.merge("C0001", "C0002")
    expected = Z["series_A"] + Z["series_B"]

    pd.testing.assert_series_equal(
        merged.profile,
        expected.rename("C0004"),
    )
    assert merged.members == ("series_A", "series_B")
    assert merged.size == 2
    assert clusters.n_clusters == 2
    assert clusters.n_original_series == 3
    print("TEST 2 — Soma e gestão de clusters: OK")

    # ---------------------------------------------------------
    # TEST 3 — Remaining cluster and membership
    # ---------------------------------------------------------
    membership = clusters.membership_frame()
    assert set(membership["cluster_size"]) == {1, 2}
    assert clusters.get("C0003").members == ("series_C",)
    print("TEST 3 — Membership: OK")

    # ---------------------------------------------------------
    # TEST 4 — Missing values propagate
    # ---------------------------------------------------------
    a = pd.Series([1.0, np.nan, 3.0], index=[0, 1, 2])
    b = pd.Series([2.0, 4.0, np.nan], index=[0, 1, 2])
    summed = aggregate_profiles(a, b)
    assert summed.iloc[0] == 3.0
    assert np.isnan(summed.iloc[1])
    assert np.isnan(summed.iloc[2])
    print("TEST 4 — Missing values: OK")

    # ---------------------------------------------------------
    # TEST 5 — Absolute-sum ablation
    # ---------------------------------------------------------
    abs_sum = aggregate_profiles(
        pd.Series([-2.0, 1.0], index=[0, 1]),
        pd.Series([1.0, -3.0], index=[0, 1]),
        operator="sum_abs",
    )
    assert abs_sum.tolist() == [3.0, 4.0]
    print("TEST 5 — Operador sum_abs: OK")

    # ---------------------------------------------------------
    # TEST 6 — Reject invalid merges
    # ---------------------------------------------------------
    try:
        clusters.merge("C0003", "C0003")
    except ValueError:
        pass
    else:
        raise AssertionError("Merging a cluster with itself must fail.")

    try:
        aggregate_profiles(
            pd.Series([1, 2], index=[0, 1]),
            pd.Series([1, 2], index=[1, 2]),
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Mismatched indexes must fail.")

    print("TEST 5 — Validação de operações: OK")
    print("\nTodos os testes de aggregation.py passaram.")
    print("\nClusters ativos:")
    print(clusters.membership_frame())
