"""
Aggregation and cluster management for Pairwise Aggregation.

Methodological conventions
--------------------------
- Each original series is expected to have been z-score standardized by
  preprocessing.py before entering this module.
- A merged profile is the pointwise SUM of its two parent profiles.
- Aggregated profiles are NOT re-standardized after a merge.
- Missingness is handled conservatively: the merged value is NaN wherever
  either parent profile is NaN. No missing value is silently treated as zero.
- Cluster membership is retained explicitly and checked to avoid duplicate
  membership across active clusters.

This module does not compute similarities or evaluate anomaly preservation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Tuple

import numpy as np
import pandas as pd


@dataclass
class Cluster:
    """An active cluster and its current aggregated time-series profile."""

    cluster_id: str
    members: Tuple[str, ...]
    profile: pd.Series

    @property
    def size(self) -> int:
        """Number of original series represented by this cluster."""
        return len(self.members)


class ClusterCollection:
    """
    Manage the active clusters during bottom-up pairwise aggregation.

    The collection starts with one cluster per original series. Each accepted
    merge replaces two parent clusters with one new cluster. The original
    series names remain available through each cluster's `members` tuple.
    """

    def __init__(self, clusters: Iterable[Cluster]):
        clusters = list(clusters)
        if not clusters:
            raise ValueError("At least one cluster is required.")

        self._clusters: Dict[str, Cluster] = {}
        for cluster in clusters:
            if cluster.cluster_id in self._clusters:
                raise ValueError(f"Duplicate cluster ID: {cluster.cluster_id!r}")
            self._clusters[cluster.cluster_id] = cluster

        self._validate_membership()

    @classmethod
    def from_normalized_series(
        cls,
        normalized_series: pd.DataFrame,
        *,
        id_prefix: str = "C",
    ) -> "ClusterCollection":
        """
        Initialize one cluster per original normalized series.

        Parameters
        ----------
        normalized_series:
            DataFrame produced by preprocessing.py. Each column represents
            one original time series and must already be z-score standardized.
        id_prefix:
            Prefix used for deterministic initial cluster IDs.

        Notes
        -----
        This function does not normalize or modify the input profiles.
        """
        if not isinstance(normalized_series, pd.DataFrame):
            raise TypeError("`normalized_series` must be a pandas DataFrame.")
        if normalized_series.empty or normalized_series.shape[1] == 0:
            raise ValueError("At least one time series is required.")
        if normalized_series.columns.has_duplicates:
            raise ValueError("Original series names must be unique.")
        if not normalized_series.index.is_unique:
            raise ValueError("The time index must be unique.")

        clusters = []
        for position, name in enumerate(normalized_series.columns, start=1):
            profile = normalized_series[name].astype(float).copy()
            profile.name = f"{id_prefix}{position:04d}"
            clusters.append(
                Cluster(
                    cluster_id=f"{id_prefix}{position:04d}",
                    members=(str(name),),
                    profile=profile,
                )
            )
        return cls(clusters)

    @property
    def clusters(self) -> Mapping[str, Cluster]:
        """Read-only view of the currently active clusters."""
        return dict(self._clusters)

    @property
    def n_clusters(self) -> int:
        return len(self._clusters)

    @property
    def n_original_series(self) -> int:
        return sum(cluster.size for cluster in self._clusters.values())

    def get(self, cluster_id: str) -> Cluster:
        """Return an active cluster by ID."""
        try:
            return self._clusters[cluster_id]
        except KeyError as exc:
            raise KeyError(f"Cluster {cluster_id!r} is not active.") from exc

    def profiles_frame(self) -> pd.DataFrame:
        """Return active profiles as columns in a DataFrame."""
        if not self._clusters:
            return pd.DataFrame()
        return pd.concat(
            {
                cluster_id: cluster.profile
                for cluster_id, cluster in self._clusters.items()
            },
            axis=1,
        )

    def membership_frame(self) -> pd.DataFrame:
        """Return one row per active cluster with its original members."""
        return pd.DataFrame(
            [
                {
                    "cluster_id": cluster.cluster_id,
                    "cluster_size": cluster.size,
                    "members": cluster.members,
                }
                for cluster in self._clusters.values()
            ]
        )

    def merge(
        self,
        cluster_id_a: str,
        cluster_id_b: str,
        *,
        new_cluster_id: str | None = None,
        operator: str = "sum",
    ) -> Cluster:
        """
        Merge two active clusters by summing their current profiles.

        The parent clusters are removed and replaced by the new cluster.
        Each timestamp is retained only when both parent profiles are
        observed at that timestamp.

        The aggregate is not re-standardized.
        """
        if cluster_id_a == cluster_id_b:
            raise ValueError("A cluster cannot be merged with itself.")

        cluster_a = self.get(cluster_id_a)
        cluster_b = self.get(cluster_id_b)

        overlap = set(cluster_a.members).intersection(cluster_b.members)
        if overlap:
            raise ValueError(
                f"Clusters have overlapping original membership: {sorted(overlap)}"
            )

        if not cluster_a.profile.index.equals(cluster_b.profile.index):
            raise ValueError(
                "Parent profiles must have exactly the same time index."
            )

        if new_cluster_id is None:
            new_cluster_id = self._next_cluster_id()
        if new_cluster_id in self._clusters:
            raise ValueError(f"Cluster ID {new_cluster_id!r} already exists.")

        # Strict missing-data propagation: if either parent is missing,
        # the aggregate is missing at that timestamp.
        if operator == "sum":
            merged_profile = cluster_a.profile.add(cluster_b.profile)
        elif operator == "sum_abs":
            merged_profile = cluster_a.profile.abs().add(cluster_b.profile.abs())
        else:
            raise ValueError("operator must be 'sum' or 'sum_abs'.")
        merged_profile.name = new_cluster_id

        merged = Cluster(
            cluster_id=new_cluster_id,
            members=cluster_a.members + cluster_b.members,
            profile=merged_profile,
        )

        del self._clusters[cluster_id_a]
        del self._clusters[cluster_id_b]
        self._clusters[new_cluster_id] = merged

        self._validate_membership()
        return merged

    def _next_cluster_id(self) -> str:
        """Generate the next unused C-style cluster ID."""
        number = 1
        while f"C{number:04d}" in self._clusters:
            number += 1
        return f"C{number:04d}"

    def _validate_membership(self) -> None:
        """Ensure no original series appears in more than one active cluster."""
        seen = set()
        for cluster_id, cluster in self._clusters.items():
            if not cluster.members:
                raise ValueError(f"Cluster {cluster_id!r} has no members.")
            if len(set(cluster.members)) != len(cluster.members):
                raise ValueError(
                    f"Cluster {cluster_id!r} contains duplicate members."
                )
            duplicated = seen.intersection(cluster.members)
            if duplicated:
                raise ValueError(
                    "Original series assigned to multiple active clusters: "
                    f"{sorted(duplicated)}"
                )
            seen.update(cluster.members)


def aggregate_profiles(
    profile_a: pd.Series,
    profile_b: pd.Series,
    *,
    name: str | None = None,
    operator: str = "sum",
) -> pd.Series:
    """
    Return the pointwise sum of two profiles without re-standardization.

    The indexes must match exactly. Missing values propagate: if either input
    is missing at a timestamp, the output is missing at that timestamp.
    """
    if not isinstance(profile_a, pd.Series) or not isinstance(profile_b, pd.Series):
        raise TypeError("Both inputs must be pandas Series.")
    if not profile_a.index.equals(profile_b.index):
        raise ValueError("Profiles must have exactly the same time index.")

    a = profile_a.astype(float)
    b = profile_b.astype(float)
    if operator == "sum":
        result = a.add(b)
    elif operator == "sum_abs":
        result = a.abs().add(b.abs())
    else:
        raise ValueError("operator must be 'sum' or 'sum_abs'.")
    result.name = name
    return result


def initialize_clusters(
    normalized_series: pd.DataFrame,
    *,
    id_prefix: str = "C",
) -> ClusterCollection:
    """Convenience wrapper for initializing a ClusterCollection."""
    return ClusterCollection.from_normalized_series(
        normalized_series,
        id_prefix=id_prefix,
    )
