"""
Greedy bottom-up Pairwise Aggregation.

The module orchestrates the components implemented in:
- aggregation.py
- similarity.py
- preservation.py
- anomaly_detection.py (through an injected detector callable)

A detector must accept a pandas Series and return an iterable of timestamps
representing detected anomaly events. The same detector instance is used throughout. Detectors implementing
`detect_for_cluster_size` receive the number of original series represented
by each profile, allowing size-specific calibration.

The algorithm uses signed Pearson correlation, pointwise summation of the
already z-score-standardized profiles (without re-standardizing aggregates),
and F1 >= f1_threshold as the merge acceptance rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Hashable, Iterable

import numpy as np
import pandas as pd

from aggregation import ClusterCollection, aggregate_profiles
from preservation import (
    PreservationMetrics,
    evaluate_preservation,
    union_anomaly_sets,
)
from similarity import compute_similarity, select_candidate_pairs


AnomalyDetector = Callable[[pd.Series], Iterable[Hashable]]


@dataclass(frozen=True)
class MergeRecord:
    """Audit record for one candidate merge attempt."""

    attempt: int
    state: int
    cluster_a: str
    cluster_b: str
    members_a: tuple[str, ...]
    members_b: tuple[str, ...]
    correlation: float
    n_pair_observations: int
    precision: float
    recall: float
    f1: float
    true_positives: int
    false_positives: int
    false_negatives: int
    status: str
    accepted: bool
    resulting_cluster_id: str | None


@dataclass
class PairwiseAggregationResult:
    """Final clustering, anomaly sets and complete merge-attempt history."""

    clusters: ClusterCollection
    history: pd.DataFrame
    original_anomalies: dict[str, set]
    cluster_reference_anomalies: dict[str, set]
    cluster_detected_anomalies: dict[str, set]
    n_initial_series: int
    n_final_clusters: int
    f1_threshold: float
    correlation_threshold: float

    @property
    def reduction_ratio(self) -> float:
        """Fraction of original series removed by aggregation."""
        if self.n_initial_series == 0:
            return 0.0
        return 1.0 - self.n_final_clusters / self.n_initial_series

    def final_profiles(self) -> pd.DataFrame:
        """Final aggregate profiles, one column per cluster."""
        return self.clusters.profiles_frame()

    def final_membership(self) -> pd.DataFrame:
        """Final cluster-to-original-series membership."""
        return self.clusters.membership_frame()


def _validate_detector_output(
    output: Iterable[Hashable],
    *,
    profile_index: pd.Index,
    profile_label: str,
) -> set:
    if output is None:
        raise TypeError(
            f"Detector returned None for {profile_label}; return an empty "
            "iterable if no events are detected."
        )
    try:
        events = set(output)
    except TypeError as exc:
        raise TypeError(
            f"Detector output for {profile_label} must contain hashable timestamps."
        ) from exc

    for timestamp in events:
        missing = pd.isna(timestamp)
        if isinstance(missing, (bool, np.bool_)) and missing:
            raise ValueError(
                f"Detector returned a missing timestamp for {profile_label}."
            )

    unknown = events.difference(set(profile_index))
    if unknown:
        raise ValueError(
            f"Detector returned timestamps outside {profile_label}'s index: "
            f"{list(unknown)[:5]}"
        )
    return events


def _detect(
    detector: AnomalyDetector,
    profile: pd.Series,
    *,
    profile_label: str,
    cluster_size: int = 1,
) -> set:
    """Apply detector using cluster-size calibration when supported."""
    size_aware = getattr(detector, "detect_for_cluster_size", None)
    if callable(size_aware):
        output = size_aware(profile.copy(), cluster_size=cluster_size)
    else:
        output = detector(profile.copy())
    return _validate_detector_output(
        output,
        profile_index=profile.index,
        profile_label=profile_label,
    )


def _validate_input(data: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("`normalized_series` must be a pandas DataFrame.")
    if data.empty or data.shape[1] == 0:
        raise ValueError("At least one original time series is required.")
    if data.columns.has_duplicates:
        raise ValueError("Original series names must be unique.")
    if not data.index.is_unique:
        raise ValueError("The time index must be unique.")
    if not data.index.is_monotonic_increasing:
        raise ValueError("The time index must be sorted in ascending order.")

    names = [str(name) for name in data.columns]
    if len(set(names)) != len(names):
        raise ValueError(
            "Original series names must remain unique when converted to strings."
        )

    result = data.copy()
    result.columns = names
    # Convert non-numeric and infinite values to NaN; never impute them.
    result = result.apply(pd.to_numeric, errors="coerce").astype(float)
    result = result.replace([np.inf, -np.inf], np.nan)
    return result


def run_pairwise_aggregation(
    normalized_series: pd.DataFrame,
    *,
    detector: AnomalyDetector,
    correlation_threshold: float,
    f1_threshold: float = 0.90,
    min_periods: int = 3,
    tolerance_steps: int = 0,
    aggregation_operator: str = "sum",
    id_prefix: str = "C",
    merged_id_prefix: str = "M",
    max_cluster_size: int | None = None,
) -> PairwiseAggregationResult:
    """
    Execute the Pairwise Aggregation cycle.

    Parameters
    ----------
    normalized_series:
        DataFrame with one original time series per column. Each series must
        already have been z-score standardized once by preprocessing.py.
        Aggregated profiles are summed and are NOT re-standardized.
    detector:
        Callable returning event representative timestamps. Optionally it may
        implement `detect_for_cluster_size(series, cluster_size)` to select a
        calibrated threshold for each cluster size.
    correlation_threshold:
        Minimum signed Pearson correlation required for candidate pairs.
        This is independent of the F1 threshold.
    f1_threshold:
        Minimum F1 required to accept a merge. Default is 0.90.
    min_periods:
        Minimum pairwise-complete observations used for Pearson correlation.
    tolerance_steps:
        Optional one-to-one event matching tolerance, in sample positions.
        Default 0 means exact timestamp matching.
    aggregation_operator:
        'sum' for the main method or 'sum_abs' for the ablation.
    id_prefix:
        Prefix for initial singleton cluster IDs.
    merged_id_prefix:
        Prefix for IDs assigned to accepted merged clusters.
    max_cluster_size:
        Optional maximum number of original series represented by any
        cluster. Candidate merges exceeding this limit are not evaluated.
        Use 8 with the supplied cluster-size calibration map.

    Returns
    -------
    PairwiseAggregationResult
        Final clusters, original/reference/detected anomaly sets and an audit
        table with every candidate merge attempt.

    Algorithm
    ---------
    At a fixed clustering state, candidate pairs are ordered by decreasing
    signed Pearson correlation. A rejected pair is skipped for the remainder
    of that state. If a pair is accepted, the two clusters are replaced by
    their pointwise sum, and all pairwise similarities are recomputed from
    the updated active profiles. If all eligible pairs are rejected, the
    algorithm terminates.

    Operational preservation reference
    -----------------------------------
    For a candidate merge, the reference event set is the union of the event
    timestamps detected in all original series belonging to its two parent
    clusters. This is a detector-derived operational reference, not ground
    truth. Injected anomaly labels must be used separately for independent
    external evaluation.
    """
    if not callable(detector):
        raise TypeError("`detector` must be callable.")
    if not -1.0 <= correlation_threshold <= 1.0:
        raise ValueError("`correlation_threshold` must be between -1 and 1.")
    if not 0.0 <= f1_threshold <= 1.0:
        raise ValueError("`f1_threshold` must be between 0 and 1.")
    if not isinstance(min_periods, int) or min_periods < 2:
        raise ValueError("`min_periods` must be an integer >= 2.")
    if not isinstance(tolerance_steps, int) or tolerance_steps < 0:
        raise ValueError("`tolerance_steps` must be a non-negative integer.")
    if aggregation_operator not in {"sum", "sum_abs"}:
        raise ValueError("aggregation_operator must be 'sum' or 'sum_abs'.")
    if not id_prefix or not merged_id_prefix:
        raise ValueError("Cluster ID prefixes cannot be empty.")
    if max_cluster_size is not None and (
        not isinstance(max_cluster_size, int) or max_cluster_size < 1
    ):
        raise ValueError("max_cluster_size must be None or a positive integer.")

    data = _validate_input(normalized_series)
    if max_cluster_size is not None and data.shape[1] > max_cluster_size:
        # The input consists of singleton clusters, so this is not itself
        # invalid: only individual cluster memberships are bounded. The
        # algorithm will enforce the bound on every proposed merge.
        pass

    # Detect each original series once. These sets remain immutable throughout
    # the greedy process and form the operational reference for every cluster.
    original_anomalies: dict[str, set] = {
        name: _detect(
            detector,
            data[name],
            profile_label=f"original series {name!r}",
            cluster_size=1,
        )
        for name in data.columns
    }

    clusters = ClusterCollection.from_normalized_series(
        data,
        id_prefix=id_prefix,
    )

    cluster_references: dict[str, set] = {
        cluster_id: set(original_anomalies[cluster.members[0]])
        for cluster_id, cluster in clusters.clusters.items()
    }

    records: list[MergeRecord] = []
    attempt_number = 0
    state_number = 0
    accepted_merge_number = 0

    while clusters.n_clusters >= 2:
        state_number += 1
        active_profiles = clusters.profiles_frame()

        similarity = compute_similarity(
            active_profiles,
            min_periods=min_periods,
        )
        candidate_pairs = select_candidate_pairs(
            similarity,
            correlation_threshold=correlation_threshold,
        ).pairs

        if candidate_pairs.empty:
            break

        accepted_in_state = False

        # The candidate list is fixed for this state. Rejected pairs are not
        # restored/revisited until a successful merge creates a new state.
        for pair in candidate_pairs.itertuples(index=False):
            id_a = str(pair.series_i)
            id_b = str(pair.series_j)

            cluster_a = clusters.get(id_a)
            cluster_b = clusters.get(id_b)

            # Explicitly enforce the calibrated cluster-size domain before
            # invoking the detector. Oversized candidate merges are skipped.
            proposed_size = cluster_a.size + cluster_b.size
            if max_cluster_size is not None and proposed_size > max_cluster_size:
                continue

            reference = union_anomaly_sets(
                [cluster_references[id_a], cluster_references[id_b]]
            )

            candidate_profile = aggregate_profiles(
                cluster_a.profile,
                cluster_b.profile,
                name="candidate_aggregate",
                operator=aggregation_operator,
            )

            candidate_events = _detect(
                detector,
                candidate_profile,
                profile_label=f"candidate merge {id_a!r} + {id_b!r}",
                cluster_size=cluster_a.size + cluster_b.size,
            )

            metrics: PreservationMetrics = evaluate_preservation(
                reference_anomalies=reference,
                detected_anomalies=candidate_events,
                time_index=data.index,
                tolerance_steps=tolerance_steps,
            )

            # An empty reference and an empty detected set provide no
            # evidence that anomaly information has been preserved. Treat
            # this case as inconclusive, never as an accepted merge, even if
            # the metric implementation assigns the conventional value F1=1.
            if len(reference) == 0 and len(candidate_events) == 0:
                status = "inconclusive"
                accepted = False
                recorded_f1 = np.nan
            elif len(reference) == 0 or len(candidate_events) == 0:
                # If only one set is empty, preservation has failed.
                status = "rejected"
                accepted = False
                recorded_f1 = metrics.f1
            else:
                accepted = metrics.f1 >= f1_threshold
                status = "accepted" if accepted else "rejected"
                recorded_f1 = metrics.f1

            attempt_number += 1
            new_id = None

            if accepted:
                accepted_merge_number += 1
                new_id = f"{merged_id_prefix}{accepted_merge_number:06d}"

            records.append(
                MergeRecord(
                    attempt=attempt_number,
                    state=state_number,
                    cluster_a=id_a,
                    cluster_b=id_b,
                    members_a=cluster_a.members,
                    members_b=cluster_b.members,
                    correlation=float(pair.correlation),
                    n_pair_observations=int(pair.n_observations),
                    precision=metrics.precision,
                    recall=metrics.recall,
                    f1=recorded_f1,
                    true_positives=metrics.true_positives,
                    false_positives=metrics.false_positives,
                    false_negatives=metrics.false_negatives,
                    status=status,
                    accepted=accepted,
                    resulting_cluster_id=new_id,
                )
            )

            if not accepted:
                continue

            clusters.merge(
                id_a, id_b, new_cluster_id=new_id, operator=aggregation_operator
            )
            cluster_references[new_id] = reference
            del cluster_references[id_a]
            del cluster_references[id_b]

            accepted_in_state = True
            # Recompute similarities after this accepted merge.
            break

        if not accepted_in_state:
            # All eligible pairs in this state failed the preservation test.
            break

    # Store detections on the final aggregates for downstream reporting.
    final_detected = {
        cluster_id: _detect(
            detector,
            cluster.profile,
            profile_label=f"final cluster {cluster_id!r}",
            cluster_size=clusters.get(cluster_id).size,
        )
        for cluster_id, cluster in clusters.clusters.items()
    }
    if max_cluster_size is not None:
        oversized = {
            cluster_id: cluster.size
            for cluster_id, cluster in clusters.clusters.items()
            if cluster.size > max_cluster_size
        }
        if oversized:
            raise RuntimeError(
                f"Final clusters exceed max_cluster_size={max_cluster_size}: "
                f"{oversized}"
            )

    history_columns = [
        "attempt", "state", "cluster_a", "cluster_b", "members_a", "members_b",
        "correlation", "n_pair_observations", "precision", "recall", "f1",
        "true_positives", "false_positives", "false_negatives", "status",
        "accepted",
        "resulting_cluster_id",
    ]
    history = pd.DataFrame(
        [record.__dict__ for record in records],
        columns=history_columns,
    )

    return PairwiseAggregationResult(
        clusters=clusters,
        history=history,
        original_anomalies=original_anomalies,
        cluster_reference_anomalies=cluster_references,
        cluster_detected_anomalies=final_detected,
        n_initial_series=data.shape[1],
        n_final_clusters=clusters.n_clusters,
        f1_threshold=float(f1_threshold),
        correlation_threshold=float(correlation_threshold),
    )


# Short alias for interactive use.
pairwise_aggregation = run_pairwise_aggregation
