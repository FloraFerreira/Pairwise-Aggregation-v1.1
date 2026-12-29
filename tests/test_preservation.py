import numpy as np
import pandas as pd

from preservation import (
    union_anomaly_sets,
    evaluate_preservation,
    metrics_from_counts,
    metrics_to_dict,
)


def test_preservation_module_behaviour():
    # ---------------------------------------------------------
    # TEST 1 — Union of original anomaly sets
    # ---------------------------------------------------------
    reference = union_anomaly_sets([
        {1, 2, 3},
        {3, 4},
        {7},
    ])
    assert reference == {1, 2, 3, 4, 7}
    print("TEST 1 — União de anomalias: OK")

    # ---------------------------------------------------------
    # TEST 2 — Exact matching and standard metrics
    # ---------------------------------------------------------
    result = evaluate_preservation(
        reference_anomalies={1, 2, 3, 4},
        detected_anomalies={2, 3, 4, 5},
    )

    assert result.true_positives == 3
    assert result.false_positives == 1
    assert result.false_negatives == 1
    assert np.isclose(result.precision, 0.75)
    assert np.isclose(result.recall, 0.75)
    assert np.isclose(result.f1, 0.75)
    print("TEST 2 — Precision, Recall e F1 exatos: OK")

    # ---------------------------------------------------------
    # TEST 3 — Empty-set conventions
    # ---------------------------------------------------------
    both_empty = evaluate_preservation(set(), set())
    assert both_empty.precision == 1.0
    assert both_empty.recall == 1.0
    assert both_empty.f1 == 1.0

    missed_all = evaluate_preservation({1, 2}, set())
    assert missed_all.precision == 0.0
    assert missed_all.recall == 0.0
    assert missed_all.f1 == 0.0

    introduced_only = evaluate_preservation(set(), {1, 2})
    assert introduced_only.precision == 0.0
    assert introduced_only.recall == 0.0
    assert introduced_only.f1 == 0.0
    print("TEST 3 — Casos vazios: OK")

    # ---------------------------------------------------------
    # TEST 4 — Tolerance of +/- one observation
    # ---------------------------------------------------------
    time_index = pd.date_range("2025-01-01", periods=10, freq="h")
    exact = evaluate_preservation(
        reference_anomalies={time_index[4]},
        detected_anomalies={time_index[5]},
    )
    tolerant = evaluate_preservation(
        reference_anomalies={time_index[4]},
        detected_anomalies={time_index[5]},
        time_index=time_index,
        tolerance_steps=1,
    )

    assert exact.f1 == 0.0
    assert tolerant.true_positives == 1
    assert tolerant.f1 == 1.0
    print("TEST 4 — Tolerância temporal: OK")

    # ---------------------------------------------------------
    # TEST 5 — One-to-one matching
    # ---------------------------------------------------------
    one_to_one = evaluate_preservation(
        reference_anomalies={time_index[4]},
        detected_anomalies={time_index[3], time_index[5]},
        time_index=time_index,
        tolerance_steps=1,
    )
    assert one_to_one.true_positives == 1
    assert one_to_one.false_positives == 1
    assert one_to_one.false_negatives == 0
    print("TEST 5 — Correspondência um-para-um: OK")

    # ---------------------------------------------------------
    # TEST 6 — Convert metrics to a dictionary
    # ---------------------------------------------------------
    as_dict = metrics_to_dict(result)
    assert as_dict["TP"] == 3
    assert as_dict["FP"] == 1
    assert as_dict["FN"] == 1
    assert as_dict["f1"] == 0.75
    print("TEST 6 — Exportação de métricas: OK")

    print("\nTodos os testes de preservation.py passaram.")
    print(metrics_to_dict(result))
