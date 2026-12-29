"""
Similarity computation and candidate-pair selection for Pairwise Aggregation.

Main methodological choices
----------------------------
- Similarity: signed Pearson correlation (not absolute correlation).
- Pairwise missing-data handling: pairwise-complete observations.
- Candidate rule: r(i, j) >= correlation_threshold.
- Self-pairs and undefined correlations are excluded.
- Candidate pairs are sorted by descending correlation, with deterministic
  alphabetical tie-breaking.

The correlation threshold is deliberately supplied by the caller. It is not
the F1 anomaly-preservation threshold used by the aggregation algorithm.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from preprocessing import CorrelationResult, pairwise_pearson


@dataclass
class SimilarityResult:
    """Correlation matrix and paired-observation counts."""

    correlations: pd.DataFrame
    n_observations: pd.DataFrame


@dataclass
class CandidatePairsResult:
    """Ordered list of eligible pairs under the signed Pearson threshold."""

    pairs: pd.DataFrame
    correlation_threshold: float


def compute_similarity(
    normalized_series: pd.DataFrame,
    *,
    min_periods: int = 3,
    constant_tol: float = 1e-12,
) -> SimilarityResult:
    """
    Compute the signed Pearson correlation matrix.

    Parameters
    ----------
    normalized_series:
        DataFrame with one (already preprocessed) series per column.
        This function does not standardize or otherwise modify the data.
    min_periods:
        Minimum number of pairwise-complete observations required.
    constant_tol:
        Standard-deviation tolerance used to identify constant pairwise data.

    Returns
    -------
    SimilarityResult
        Correlation matrix and corresponding paired-observation counts.
    """
    if not isinstance(normalized_series, pd.DataFrame):
        raise TypeError("`normalized_series` must be a pandas DataFrame.")
    if normalized_series.empty or normalized_series.shape[1] < 2:
        raise ValueError("At least two time series are required.")
    if normalized_series.columns.has_duplicates:
        raise ValueError("Series names must be unique.")

    result: CorrelationResult = pairwise_pearson(
        normalized_series,
        min_periods=min_periods,
        constant_tol=constant_tol,
    )
    return SimilarityResult(
        correlations=result.correlations,
        n_observations=result.n_observations,
    )


def select_candidate_pairs(
    similarity: SimilarityResult,
    *,
    correlation_threshold: float,
) -> CandidatePairsResult:
    """
    Select pairs whose signed Pearson correlation meets the threshold.

    Only unique unordered pairs are returned (i < j in column order).
    Pairs with NaN correlation are excluded. Negative correlations are not
    converted to absolute values and therefore do not qualify for a positive
    threshold.

    The output is sorted by:
      1. correlation descending;
      2. first series name ascending;
      3. second series name ascending.

    Parameters
    ----------
    similarity:
        Result returned by `compute_similarity`.
    correlation_threshold:
        Minimum signed Pearson correlation. Must be in [0, 1] for the
        positive-similarity aggregation strategy.
    """
    if not isinstance(similarity, SimilarityResult):
        raise TypeError("`similarity` must be a SimilarityResult.")
    if not -1.0 <= correlation_threshold <= 1.0:
        raise ValueError("`correlation_threshold` must be between -1 and 1.")

    corr = similarity.correlations
    counts = similarity.n_observations

    if not corr.index.equals(corr.columns):
        raise ValueError("Correlation matrix must have matching row/column labels.")
    if not counts.index.equals(corr.index) or not counts.columns.equals(corr.columns):
        raise ValueError("Observation-count matrix must match the correlation matrix.")

    records = []
    names = list(corr.columns)

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            name_i = names[i]
            name_j = names[j]
            value = corr.loc[name_i, name_j]

            if pd.isna(value) or float(value) < correlation_threshold:
                continue

            records.append(
                {
                    "series_i": name_i,
                    "series_j": name_j,
                    "correlation": float(value),
                    "n_observations": int(counts.loc[name_i, name_j]),
                }
            )

    pairs = pd.DataFrame(
        records,
        columns=["series_i", "series_j", "correlation", "n_observations"],
    )

    if not pairs.empty:
        pairs = (
            pairs.assign(
                _sort_i=pairs["series_i"].astype(str),
                _sort_j=pairs["series_j"].astype(str),
            )
            .sort_values(
                ["correlation", "_sort_i", "_sort_j"],
                ascending=[False, True, True],
                kind="mergesort",
            )
            .drop(columns=["_sort_i", "_sort_j"])
            .reset_index(drop=True)
        )

    return CandidatePairsResult(
        pairs=pairs,
        correlation_threshold=float(correlation_threshold),
    )


def get_candidate_pairs(
    normalized_series: pd.DataFrame,
    *,
    correlation_threshold: float,
    min_periods: int = 3,
    constant_tol: float = 1e-12,
) -> tuple[SimilarityResult, CandidatePairsResult]:
    """
    Convenience function to compute similarity and select candidate pairs.
    """
    similarity = compute_similarity(
        normalized_series,
        min_periods=min_periods,
        constant_tol=constant_tol,
    )
    candidates = select_candidate_pairs(
        similarity,
        correlation_threshold=correlation_threshold,
    )
    return similarity, candidates
