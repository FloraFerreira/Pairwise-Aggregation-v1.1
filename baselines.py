"""
Baseline methods for Pairwise Aggregation experiments.

Implemented baselines
---------------------
1. Hierarchical clustering (HC) on signed Pearson-correlation dissimilarity
   d(i,j) = 1 - r(i,j), with configurable linkage and an exact target number
   of clusters.
2. Random aggregation, which repeatedly selects two active clusters uniformly
   at random and sums their profiles until the same target cluster count is
   reached.

All methods use the same input convention:
- original profiles are z-score standardized once before this module;
- cluster profiles are pointwise sums;
- merged profiles are not re-standardized;
- missing values propagate (no implicit imputation).

Optional anomaly-preservation metrics use the same detector interface as
algorithm.py. These are operational, detector-derived metrics, not independent
ground truth. Evaluate injected synthetic labels separately.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Hashable, Iterable

import numpy as np
import pandas as pd

from aggregation import Cluster, ClusterCollection
from preservation import evaluate_preservation, union_anomaly_sets
from preprocessing import pairwise_pearson


AnomalyDetector = Callable[[pd.Series], Iterable[Hashable]]
_ALLOWED_LINKAGES = {"single", "complete", "average", "weighted"}


@dataclass
class BaselineResult:
    """Common output structure for baseline methods."""

    method: str
    clusters: ClusterCollection
    history: pd.DataFrame
    anomaly_metrics: pd.DataFrame
    n_initial_series: int
    n_final_clusters: int
    random_seed: int | None = None
    linkage: str | None = None

    @property
    def reduction_ratio(self) -> float:
        if self.n_initial_series == 0:
            return 0.0
        return 1.0 - self.n_final_clusters / self.n_initial_series

    def final_profiles(self) -> pd.DataFrame:
        return self.clusters.profiles_frame()

    def final_membership(self) -> pd.DataFrame:
        return self.clusters.membership_frame()


def _validate_input(normalized_series: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(normalized_series, pd.DataFrame):
        raise TypeError("`normalized_series` must be a pandas DataFrame.")
    if normalized_series.empty or normalized_series.shape[1] == 0:
        raise ValueError("At least one original series is required.")
    if normalized_series.columns.has_duplicates:
        raise ValueError("Series names must be unique.")
    if not normalized_series.index.is_unique:
        raise ValueError("The time index must be unique.")
    if not normalized_series.index.is_monotonic_increasing:
        raise ValueError("The time index must be sorted.")
    names = [str(name) for name in normalized_series.columns]
    if len(set(names)) != len(names):
        raise ValueError("Series names must be unique after conversion to strings.")
    data = normalized_series.copy()
    data.columns = names
    data = data.apply(pd.to_numeric, errors="coerce").astype(float)
    return data.replace([np.inf, -np.inf], np.nan)


def _validate_target(n_series: int, n_clusters: int) -> None:
    if not isinstance(n_clusters, int) or not 1 <= n_clusters <= n_series:
        raise ValueError("`n_clusters` must be an integer between 1 and n_series.")


def _detect_events(
    detector: AnomalyDetector | None,
    profile: pd.Series,
    *,
    label: str,
) -> set:
    if detector is None:
        return set()
    output = detector(profile.copy())
    if output is None:
        raise TypeError(f"Detector returned None for {label}.")
    events = set(output)
    if any(pd.isna(value) for value in events):
        raise ValueError(f"Detector returned a missing timestamp for {label}.")
    unknown = events.difference(set(profile.index))
    if unknown:
        raise ValueError(
            f"Detector returned timestamps outside {label}'s index: "
            f"{list(unknown)[:5]}"
        )
    return events


def _build_clusters_from_groups(
    data: pd.DataFrame,
    groups: list[list[str]],
    *,
    prefix: str,
) -> ClusterCollection:
    clusters = []
    for i, members in enumerate(groups, start=1):
        profile = data[members].sum(axis=1, min_count=len(members))
        cluster_id = f"{prefix}{i:04d}"
        profile.name = cluster_id
        clusters.append(
            Cluster(
                cluster_id=cluster_id,
                members=tuple(members),
                profile=profile,
            )
        )
    return ClusterCollection(clusters)


def _anomaly_metrics(
    clusters: ClusterCollection,
    original_events: dict[str, set],
    detector: AnomalyDetector | None,
    *,
    time_index: pd.Index,
    tolerance_steps: int,
) -> pd.DataFrame:
    columns = [
        "cluster_id", "cluster_size", "n_reference", "n_detected",
        "precision", "recall", "f1",
    ]
    rows = []
    for cluster_id, cluster in clusters.clusters.items():
        reference = union_anomaly_sets(
            original_events[name] for name in cluster.members
        )
        detected = _detect_events(
            detector,
            cluster.profile,
            label=f"final cluster {cluster_id!r}",
        )
        if detector is None:
            # No detector supplied: metrics are intentionally unavailable.
            precision = recall = f1 = np.nan
            n_detected = np.nan
            n_reference = len(reference)
        else:
            metrics = evaluate_preservation(
                reference,
                detected,
                time_index=time_index,
                tolerance_steps=tolerance_steps,
            )
            precision = metrics.precision
            recall = metrics.recall
            f1 = metrics.f1
            n_detected = metrics.n_detected
            n_reference = metrics.n_reference

        rows.append(
            {
                "cluster_id": cluster_id,
                "cluster_size": cluster.size,
                "n_reference": n_reference,
                "n_detected": n_detected,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def hierarchical_clustering_baseline(
    normalized_series: pd.DataFrame,
    *,
    n_clusters: int,
    linkage: str = "average",
    min_periods: int = 3,
    detector: AnomalyDetector | None = None,
    tolerance_steps: int = 0,
) -> BaselineResult:
    """
    Run a hierarchical clustering baseline and aggregate each resulting group.

    Dissimilarity is d(i,j) = 1 - r(i,j), where r is signed pairwise Pearson
    correlation. Undefined correlations (e.g. constant or insufficiently
    overlapping series) are assigned r=0, hence d=1, and are therefore treated
    as maximally uncorrelated rather than as positively similar.

    `scipy.cluster.hierarchy.cut_tree` is used to obtain exactly `n_clusters`
    groups. Linkage choices are single, complete, average and weighted.
    """
    data = _validate_input(normalized_series)
    n = data.shape[1]
    _validate_target(n, n_clusters)
    if n < 2:
        groups = [[name] for name in data.columns]
        clusters = _build_clusters_from_groups(data, groups, prefix="H")
        return BaselineResult(
            method="hierarchical_clustering",
            clusters=clusters,
            history=pd.DataFrame(),
            anomaly_metrics=_anomaly_metrics(
                clusters, {name: _detect_events(detector, data[name], label=name)
                           for name in data.columns},
                detector, time_index=data.index, tolerance_steps=tolerance_steps
            ),
            n_initial_series=n,
            n_final_clusters=n,
            linkage=linkage,
        )
    if linkage not in _ALLOWED_LINKAGES:
        raise ValueError(
            f"`linkage` must be one of {sorted(_ALLOWED_LINKAGES)}."
        )
    if not isinstance(min_periods, int) or min_periods < 2:
        raise ValueError("`min_periods` must be an integer >= 2.")

    try:
        from scipy.cluster.hierarchy import cut_tree, linkage as scipy_linkage
        from scipy.spatial.distance import squareform
    except ImportError as exc:
        raise ImportError(
            "SciPy is required for hierarchical clustering. Install with "
            "`pip install scipy`."
        ) from exc

    corr_result = pairwise_pearson(data, min_periods=min_periods)
    corr = corr_result.correlations.to_numpy(dtype=float)
    # Symmetrize defensively and define undefined correlations as zero.
    corr = np.where(np.isfinite(corr), corr, 0.0)
    corr = (corr + corr.T) / 2.0
    np.fill_diagonal(corr, 1.0)
    distance = np.clip(1.0 - corr, 0.0, 2.0)
    np.fill_diagonal(distance, 0.0)

    condensed = squareform(distance, checks=True)
    tree = scipy_linkage(condensed, method=linkage)
    labels = cut_tree(tree, n_clusters=[n_clusters]).reshape(-1)

    groups = []
    for label in sorted(np.unique(labels)):
        group = [
            str(data.columns[i])
            for i in range(n)
            if labels[i] == label
        ]
        groups.append(group)

    clusters = _build_clusters_from_groups(data, groups, prefix="H")

    original_events = {
        name: _detect_events(detector, data[name], label=f"original series {name!r}")
        for name in data.columns
    }
    metrics = _anomaly_metrics(
        clusters,
        original_events,
        detector,
        time_index=data.index,
        tolerance_steps=tolerance_steps,
    )

    history = pd.DataFrame(
        {
            "cluster_id": list(clusters.clusters),
            "members": [c.members for c in clusters.clusters.values()],
            "cluster_size": [c.size for c in clusters.clusters.values()],
        }
    )

    return BaselineResult(
        method="hierarchical_clustering",
        clusters=clusters,
        history=history,
        anomaly_metrics=metrics,
        n_initial_series=n,
        n_final_clusters=clusters.n_clusters,
        linkage=linkage,
    )


def random_aggregation_baseline(
    normalized_series: pd.DataFrame,
    *,
    n_clusters: int,
    random_state: int | None = None,
    detector: AnomalyDetector | None = None,
    tolerance_steps: int = 0,
) -> BaselineResult:
    """
    Randomly aggregate pairs until exactly `n_clusters` remain.

    At each step, two active clusters are sampled uniformly without
    replacement, then merged by pointwise summation. The same aggregation and
    missing-value propagation rules as the proposed method are used.

    For a meaningful comparison, use the same `n_clusters` as the output of
    Pairwise Aggregation. Repeat this baseline over multiple random seeds.
    """
    data = _validate_input(normalized_series)
    n = data.shape[1]
    _validate_target(n, n_clusters)

    original_events = {
        name: _detect_events(detector, data[name], label=f"original series {name!r}")
        for name in data.columns
    }

    collection = ClusterCollection.from_normalized_series(
        data,
        id_prefix="R",
    )
    rng = np.random.default_rng(random_state)
    records = []
    step = 0

    while collection.n_clusters > n_clusters:
        active_ids = list(collection.clusters.keys())
        selected = rng.choice(len(active_ids), size=2, replace=False)
        id_a, id_b = active_ids[int(selected[0])], active_ids[int(selected[1])]
        cluster_a = collection.get(id_a)
        cluster_b = collection.get(id_b)

        step += 1
        new_id = f"R{n + step:04d}"
        merged = collection.merge(id_a, id_b, new_cluster_id=new_id)

        records.append(
            {
                "step": step,
                "cluster_a": id_a,
                "cluster_b": id_b,
                "members_a": cluster_a.members,
                "members_b": cluster_b.members,
                "resulting_cluster_id": merged.cluster_id,
                "resulting_members": merged.members,
                "resulting_cluster_size": merged.size,
            }
        )

    metrics = _anomaly_metrics(
        collection,
        original_events,
        detector,
        time_index=data.index,
        tolerance_steps=tolerance_steps,
    )

    return BaselineResult(
        method="random_aggregation",
        clusters=collection,
        history=pd.DataFrame(
            records,
            columns=[
                "step", "cluster_a", "cluster_b", "members_a", "members_b",
                "resulting_cluster_id", "resulting_members",
                "resulting_cluster_size",
            ],
        ),
        anomaly_metrics=metrics,
        n_initial_series=n,
        n_final_clusters=collection.n_clusters,
        random_seed=random_state,
    )


# Short aliases.
hierarchical_clustering = hierarchical_clustering_baseline
random_aggregation = random_aggregation_baseline
