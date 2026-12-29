import numpy as np
import pandas as pd
import pytest

from preprocessing import (
    align_time_series,
    pairwise_pearson,
    preprocess_collection,
    zscore_original_series,
)


def test_alignment_outer_join_preserves_missing_values():
    idx1 = pd.date_range("2025-01-01", periods=4, freq="D")
    idx2 = pd.date_range("2025-01-02", periods=4, freq="D")
    frame = align_time_series({
        "a": pd.Series([1, 2, 3, 4], index=idx1),
        "b": pd.Series([10, 20, 30, 40], index=idx2),
    })
    assert len(frame) == 5
    assert frame.isna().sum().sum() == 2


def test_zscore_each_original_series_once_and_flag_constant():
    frame = pd.DataFrame({
        "varying": [1.0, 2.0, 3.0, 4.0],
        "constant": [5.0, 5.0, 5.0, 5.0],
    })
    result = zscore_original_series(frame)
    assert np.isclose(result.normalized["varying"].mean(), 0.0)
    assert np.isclose(result.normalized["varying"].std(ddof=0), 1.0)
    assert (result.normalized["constant"] == 0).all()
    assert bool(result.metadata.loc["constant", "is_constant"])


def test_pairwise_pearson_uses_pairwise_complete_observations():
    frame = pd.DataFrame({
        "a": [1, 2, 3, 4, np.nan],
        "b": [2, 4, 6, 8, 10],
    })
    result = pairwise_pearson(frame, min_periods=3)
    assert np.isclose(result.correlations.loc["a", "b"], 1.0)
    assert result.n_observations.loc["a", "b"] == 4


def test_preprocess_collection_end_to_end():
    frame = pd.DataFrame({
        "a": [1.0, 2.0, 3.0, 4.0],
        "b": [4.0, 3.0, 2.0, 1.0],
    })
    result = preprocess_collection(frame)
    assert result.raw.shape == result.normalized.shape
    assert np.isclose(result.normalized["a"].std(ddof=0), 1.0)


def test_duplicate_timestamps_rejected():
    idx = pd.to_datetime(["2025-01-01", "2025-01-01"])
    frame = pd.DataFrame({"a": [1, 2]}, index=idx)
    with pytest.raises(ValueError):
        align_time_series(frame)
