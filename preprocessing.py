"""
Preprocessing utilities for Pairwise Aggregation.

Conventions
-----------
- Input: one column per univariate time series; rows are timestamps.
- Missing observations remain NaN. They are never silently replaced by zero.
- Each original series is z-score standardized exactly once.
- Constant series are represented by zero at observed timestamps and flagged
  in the metadata. Their Pearson correlation with another series is undefined.
- Pairwise Pearson correlations use pairwise-complete observations.

This module deliberately does not:
- detect anomalies;
- aggregate series;
- interpolate or impute missing observations;
- rescale an already aggregated profile.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Union

import numpy as np
import pandas as pd


SeriesInput = Union[pd.DataFrame, Mapping[str, pd.Series]]


@dataclass
class PreprocessingResult:
    """Output of preprocessing the original collection of time series."""

    raw: pd.DataFrame
    normalized: pd.DataFrame
    metadata: pd.DataFrame


@dataclass
class CorrelationResult:
    """Pairwise Pearson correlations and the number of paired observations."""

    correlations: pd.DataFrame
    n_observations: pd.DataFrame


def align_time_series(
    data: SeriesInput,
    *,
    join: str = "outer",
    expected_index: pd.Index | None = None,
) -> pd.DataFrame:
    """
    Convert the input collection to a time-aligned numeric DataFrame.

    Parameters
    ----------
    data:
        A DataFrame (one series per column), or a mapping from series names
        to pandas Series.
    join:
        If `data` is a mapping, use "outer" (union of timestamps) or "inner"
        (intersection of timestamps). For a DataFrame this parameter has no
        effect because its columns already share an index.
    expected_index:
        Optional explicit time index. The data are reindexed to this index.
        This is useful when the analysis requires a predefined regular grid.
        No interpolation or imputation is performed.

    Returns
    -------
    pandas.DataFrame
        Numeric, sorted, aligned data. Missing values are NaN.

    Notes
    -----
    Duplicate timestamps are rejected rather than silently aggregated.
    If duplicate timestamps need to be combined, that decision should be
    made explicitly during data preparation.
    """
    if isinstance(data, pd.DataFrame):
        frame = data.copy()
    elif isinstance(data, Mapping):
        if not data:
            raise ValueError("The input mapping contains no time series.")
        if not all(isinstance(s, pd.Series) for s in data.values()):
            raise TypeError("Every mapping value must be a pandas Series.")
        frame = pd.concat(data, axis=1, join=join)
    else:
        raise TypeError(
            "`data` must be a pandas DataFrame or a mapping of names to Series."
        )

    if frame.empty:
        raise ValueError("The input contains no observations or no series.")
    if frame.columns.has_duplicates:
        raise ValueError("Series names (DataFrame columns) must be unique.")
    if not frame.index.is_unique:
        raise ValueError(
            "Duplicate timestamps detected. Resolve them explicitly before "
            "preprocessing."
        )

    if expected_index is not None:
        if not expected_index.is_unique:
            raise ValueError("`expected_index` must contain unique timestamps.")
        frame = frame.reindex(expected_index)

    # Convert numeric-like columns, while failing clearly on non-numeric data.
    converted = {}
    for column in frame.columns:
        try:
            converted[column] = pd.to_numeric(frame[column], errors="raise")
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"Series {column!r} contains non-numeric values."
            ) from exc

    frame = pd.DataFrame(converted, index=frame.index)
    frame = frame.astype(float).sort_index()

    # Treat +/- infinity as invalid observations, consistently with missing data.
    frame = frame.replace([np.inf, -np.inf], np.nan)

    if frame.shape[1] == 0:
        raise ValueError("The input contains no time series.")

    return frame


def zscore_original_series(
    frame: pd.DataFrame,
    *,
    min_observations: int = 2,
    ddof: int = 0,
    constant_tol: float = 1e-12,
) -> PreprocessingResult:
    """
    Standardize each original series once using its observed values.

    For a non-constant series:
        z[t] = (x[t] - mean_observed) / std_observed

    Missing values remain NaN. A constant series is set to zero at observed
    timestamps and marked as constant in the metadata. A series with fewer
    than `min_observations` valid values is set to NaN and marked unusable.

    Parameters
    ----------
    frame:
        Aligned numeric DataFrame, one original series per column.
    min_observations:
        Minimum number of observed values required for standardization.
    ddof:
        Degrees of freedom used for the standard deviation. The default 0
        gives population standard deviation.
    constant_tol:
        Standard deviations at or below this tolerance are treated as zero.

    Returns
    -------
    PreprocessingResult
        `raw` is a cleaned copy of the input.
        `normalized` contains the once-standardized original series.
        `metadata` records the statistics and validity of each series.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("`frame` must be a pandas DataFrame.")
    if frame.empty or frame.shape[1] == 0:
        raise ValueError("`frame` must contain at least one series.")
    if min_observations < 2:
        raise ValueError("`min_observations` must be at least 2.")
    if ddof < 0:
        raise ValueError("`ddof` must be non-negative.")
    if constant_tol < 0:
        raise ValueError("`constant_tol` must be non-negative.")

    raw = frame.copy().astype(float).replace([np.inf, -np.inf], np.nan)
    normalized = pd.DataFrame(index=raw.index, columns=raw.columns, dtype=float)
    records = []

    for name in raw.columns:
        values = raw[name]
        observed = values.dropna()
        n_observed = int(observed.size)

        mean = float(observed.mean()) if n_observed else np.nan
        std = (
            float(observed.std(ddof=ddof))
            if n_observed > ddof
            else np.nan
        )

        insufficient = n_observed < min_observations or not np.isfinite(std)
        constant = (
            not insufficient
            and std <= constant_tol
        )

        if insufficient:
            normalized[name] = np.nan
        elif constant:
            # Preserve the observation mask, but remove the constant offset.
            normalized[name] = values.where(values.isna(), 0.0)
        else:
            normalized[name] = (values - mean) / std

        records.append(
            {
                "series": name,
                "n_observed": n_observed,
                "missing_fraction": (
                    float(values.isna().mean()) if len(values) else np.nan
                ),
                "mean": mean,
                "std": std,
                "is_constant": bool(constant),
                "is_usable": bool(not insufficient),
                "usable_for_pearson": bool(not insufficient and not constant),
            }
        )

    metadata = pd.DataFrame.from_records(records).set_index("series")
    return PreprocessingResult(
        raw=raw,
        normalized=normalized,
        metadata=metadata,
    )


def pairwise_pearson(
    frame: pd.DataFrame,
    *,
    min_periods: int = 3,
    constant_tol: float = 1e-12,
) -> CorrelationResult:
    """
    Compute signed Pearson correlations using pairwise-complete observations.

    Each pair is evaluated only at timestamps where both series are observed.
    Correlation is NaN if there are fewer than `min_periods` paired values or
    if either series is constant over those paired timestamps.

    The diagonal is 1.0 for a non-constant series with enough observations;
    otherwise it is NaN.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("`frame` must be a pandas DataFrame.")
    if frame.empty or frame.shape[1] == 0:
        raise ValueError("`frame` must contain at least one series.")
    if min_periods < 2:
        raise ValueError("`min_periods` must be at least 2.")
    if constant_tol < 0:
        raise ValueError("`constant_tol` must be non-negative.")

    data = frame.astype(float).replace([np.inf, -np.inf], np.nan)
    names = list(data.columns)
    n_series = len(names)

    corr = pd.DataFrame(np.nan, index=names, columns=names, dtype=float)
    counts = pd.DataFrame(0, index=names, columns=names, dtype=int)

    for i in range(n_series):
        x_all = data.iloc[:, i].to_numpy(dtype=float)

        for j in range(i, n_series):
            y_all = data.iloc[:, j].to_numpy(dtype=float)
            valid = np.isfinite(x_all) & np.isfinite(y_all)
            x = x_all[valid]
            y = y_all[valid]
            n = int(valid.sum())

            counts.iat[i, j] = n
            counts.iat[j, i] = n

            if n < min_periods:
                continue

            x_std = float(np.std(x, ddof=0))
            y_std = float(np.std(y, ddof=0))
            if x_std <= constant_tol or y_std <= constant_tol:
                continue

            value = float(np.corrcoef(x, y)[0, 1])
            # Guard against tiny floating-point excursions beyond [-1, 1].
            value = float(np.clip(value, -1.0, 1.0))

            corr.iat[i, j] = value
            corr.iat[j, i] = value

    return CorrelationResult(
        correlations=corr,
        n_observations=counts,
    )


def preprocess_collection(
    data: SeriesInput,
    *,
    join: str = "outer",
    expected_index: pd.Index | None = None,
    min_observations: int = 2,
    ddof: int = 0,
    constant_tol: float = 1e-12,
) -> PreprocessingResult:
    """
    Convenience function: align the collection and z-score original series.
    """
    aligned = align_time_series(
        data,
        join=join,
        expected_index=expected_index,
    )
    return zscore_original_series(
        aligned,
        min_observations=min_observations,
        ddof=ddof,
        constant_tol=constant_tol,
    )
