"""
Evaluation metrics and experiment orchestration for Pairwise Aggregation.

This module separates:
1. Operational preservation (used internally by algorithm.py to accept merges).
2. Independent external evaluation against injected anomaly timestamps.

The external evaluation compares, for each final cluster:
- reference: union of injected anomaly timestamps in its original members;
- prediction: anomaly timestamps detected on the final aggregate profile.

The detector must be fixed across methods and configurations. Injected labels
must never be used by the aggregation algorithm itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Hashable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from algorithm import PairwiseAggregationResult, run_pairwise_aggregation
from baselines import (
    BaselineResult,
    hierarchical_clustering_baseline,
    random_aggregation_baseline,
)
from preservation import evaluate_preservation, union_anomaly_sets


AnomalyDetector = Callable[[pd.Series], Iterable[Hashable]]


@dataclass
class EvaluationResult:
    """External evaluation for one clustering/aggregation result."""

    method: str
    cluster_metrics: pd.DataFrame
    summary: dict


@dataclass
class ExperimentResults:
    """Outputs of a comparative experiment across methods and random seeds."""

    runs: pd.DataFrame
    cluster_details: pd.DataFrame
    summary: pd.DataFrame
    pairwise_result: PairwiseAggregationResult


def _validate_labels(
    data: pd.DataFrame,
    injected_anomalies: Mapping[str, Iterable[Hashable]],
) -> dict[str, set]:
    if not isinstance(injected_anomalies, Mapping):
        raise TypeError("`injected_anomalies` must map series names to timestamps.")

    labels: dict[str, set] = {}
    data_names = set(map(str, data.columns))
    supplied_names = set(map(str, injected_anomalies.keys()))

    missing = data_names - supplied_names
    extra = supplied_names - data_names
    if missing:
        raise ValueError(
            f"Injected anomaly labels are missing for series: {sorted(missing)}"
        )
    if extra:
        raise ValueError(
            f"Injected anomaly labels contain unknown series: {sorted(extra)}"
        )

    source = {str(name): values for name, values in injected_anomalies.items()}
    valid_index = set(data.index)

    for name in data.columns:
        events = set(source[name])
        if any(pd.isna(value) for value in events):
            raise ValueError(f"Injected labels for {name!r} contain missing timestamps.")
        unknown = events - valid_index
        if unknown:
            raise ValueError(
                f"Injected labels for {name!r} contain timestamps outside the "
                f"data index: {list(unknown)[:5]}"
            )
        labels[name] = events

    return labels


def _detected_events(
    detector: AnomalyDetector,
    profile: pd.Series,
    *,
    cluster_id: str,
    cluster_size: int = 1,
) -> set:
    size_aware = getattr(detector, "detect_for_cluster_size", None)
    if callable(size_aware):
        output = size_aware(profile.copy(), cluster_size=cluster_size)
    else:
        output = detector(profile.copy())
    if output is None:
        raise TypeError(f"Detector returned None for cluster {cluster_id!r}.")
    events = set(output)
    if any(pd.isna(value) for value in events):
        raise ValueError(f"Detector returned missing timestamps for {cluster_id!r}.")
    unknown = events - set(profile.index)
    if unknown:
        raise ValueError(
            f"Detector returned timestamps outside cluster {cluster_id!r}: "
            f"{list(unknown)[:5]}"
        )
    return events


def _safe_mean(values: Sequence[float]) -> float:
    array = np.asarray(list(values), dtype=float)
    return float(np.nanmean(array)) if array.size and np.isfinite(array).any() else np.nan


def evaluate_partition(
    result: PairwiseAggregationResult | BaselineResult,
    injected_anomalies: Mapping[str, Iterable[Hashable]],
    *,
    detector: AnomalyDetector,
    time_index: pd.Index,
    tolerance_steps: int = 0,
) -> EvaluationResult:
    """
    Evaluate final aggregate profiles against independently injected labels.

    Metrics are computed separately for each final cluster. Micro metrics are
    obtained by summing TP/FP/FN over clusters; macro metrics are unweighted
    means of cluster-level Precision/Recall/F1.
    """
    if not isinstance(tolerance_steps, int) or tolerance_steps < 0:
        raise ValueError("`tolerance_steps` must be a non-negative integer.")

    labels = _validate_labels(
        pd.DataFrame(index=time_index, columns=[
            name
            for cluster in result.clusters.clusters.values()
            for name in cluster.members
        ]),
        injected_anomalies,
    )

    method_name = (
        "pairwise_aggregation"
        if isinstance(result, PairwiseAggregationResult)
        else result.method
    )

    rows = []
    for cluster_id, cluster in result.clusters.clusters.items():
        reference = union_anomaly_sets(labels[name] for name in cluster.members)
        detected = _detected_events(
            detector,
            cluster.profile,
            cluster_id=cluster_id,
            cluster_size=cluster.size,
        )
        metrics = evaluate_preservation(
            reference_anomalies=reference,
            detected_anomalies=detected,
            time_index=time_index,
            tolerance_steps=tolerance_steps,
        )
        rows.append(
            {
                "method": method_name,
                "cluster_id": cluster_id,
                "cluster_size": cluster.size,
                "members": cluster.members,
                "n_injected_events": metrics.n_reference,
                "n_detected_events": metrics.n_detected,
                "tp": metrics.true_positives,
                "fp": metrics.false_positives,
                "fn": metrics.false_negatives,
                "precision": metrics.precision,
                "recall": metrics.recall,
                "f1": metrics.f1,
                "tolerance_steps": tolerance_steps,
            }
        )

    details = pd.DataFrame(rows)
    tp = int(details["tp"].sum()) if not details.empty else 0
    fp = int(details["fp"].sum()) if not details.empty else 0
    fn = int(details["fn"].sum()) if not details.empty else 0

    micro_precision = tp / (tp + fp) if tp + fp else (
        1.0 if tp + fp + fn == 0 else 0.0
    )
    micro_recall = tp / (tp + fn) if tp + fn else (
        1.0 if tp + fp + fn == 0 else 0.0
    )
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if micro_precision + micro_recall
        else 0.0
    )

    sizes = [cluster.size for cluster in result.clusters.clusters.values()]
    n_initial = result.n_initial_series
    n_final = result.n_final_clusters

    summary = {
        "method": method_name,
        "n_initial_series": n_initial,
        "n_final_clusters": n_final,
        "reduction_ratio": 1.0 - n_final / n_initial if n_initial else 0.0,
        "mean_cluster_size": float(np.mean(sizes)) if sizes else np.nan,
        "max_cluster_size": int(max(sizes)) if sizes else 0,
        "macro_precision": _safe_mean(details["precision"]) if not details.empty else np.nan,
        "macro_recall": _safe_mean(details["recall"]) if not details.empty else np.nan,
        "macro_f1": _safe_mean(details["f1"]) if not details.empty else np.nan,
        "micro_precision": float(micro_precision),
        "micro_recall": float(micro_recall),
        "micro_f1": float(micro_f1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tolerance_steps": tolerance_steps,
    }

    return EvaluationResult(
        method=method_name,
        cluster_metrics=details,
        summary=summary,
    )


def evaluate_pairwise_result(
    result: PairwiseAggregationResult,
    injected_anomalies: Mapping[str, Iterable[Hashable]],
    *,
    detector: AnomalyDetector,
    time_index: pd.Index,
    tolerance_steps: int = 0,
) -> EvaluationResult:
    """Convenience wrapper for Pairwise Aggregation external evaluation."""
    return evaluate_partition(
        result,
        injected_anomalies,
        detector=detector,
        time_index=time_index,
        tolerance_steps=tolerance_steps,
    )


def _summary_by_method(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation across repetitions for numeric outcomes."""
    metrics = [
        "reduction_ratio", "mean_cluster_size", "max_cluster_size",
        "macro_precision", "macro_recall", "macro_f1",
        "micro_precision", "micro_recall", "micro_f1",
    ]
    rows = []
    for method, group in runs.groupby("method", sort=False):
        row = {"method": method, "n_runs": len(group)}
        for metric in metrics:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = (
                float(group[metric].std(ddof=1))
                if len(group) > 1 else 0.0
            )
        rows.append(row)
    return pd.DataFrame(rows)


def run_experiment_suite(
    normalized_series: pd.DataFrame,
    injected_anomalies: Mapping[str, Iterable[Hashable]],
    *,
    detector: AnomalyDetector,
    correlation_threshold: float,
    f1_threshold: float = 0.90,
    linkage_methods: Sequence[str] = ("single", "complete", "average", "weighted"),
    random_seeds: Sequence[int] = tuple(range(30)),
    min_periods: int = 3,
    tolerance_steps: int = 0,
) -> ExperimentResults:
    """
    Run Pairwise Aggregation, HC and repeated Random Aggregation fairly.

    HC and Random Aggregation are cut to the exact number of clusters returned
    by Pairwise Aggregation. Random aggregation is repeated for each supplied
    seed. HC is run once per linkage method because its result is deterministic.

    The injected labels are used only for external evaluation, never passed to
    the aggregation algorithm or baseline construction.
    """
    if not isinstance(normalized_series, pd.DataFrame):
        raise TypeError("`normalized_series` must be a pandas DataFrame.")
    if normalized_series.empty or normalized_series.shape[1] == 0:
        raise ValueError("At least one time series is required.")
    if not random_seeds:
        raise ValueError("At least one random seed is required.")
    if not linkage_methods:
        raise ValueError("At least one linkage method is required.")

    # Validate labels before running computationally expensive experiments.
    labels = _validate_labels(normalized_series, injected_anomalies)

    pairwise = run_pairwise_aggregation(
        normalized_series,
        detector=detector,
        correlation_threshold=correlation_threshold,
        f1_threshold=f1_threshold,
        min_periods=min_periods,
    )
    target_k = pairwise.n_final_clusters

    pairwise_eval = evaluate_partition(
        pairwise,
        labels,
        detector=detector,
        time_index=normalized_series.index,
        tolerance_steps=tolerance_steps,
    )
    run_rows = [{"seed": None, "linkage": None, **pairwise_eval.summary}]
    detail_frames = [pairwise_eval.cluster_metrics.assign(seed=None, linkage=None)]

    for linkage_method in linkage_methods:
        hc = hierarchical_clustering_baseline(
            normalized_series,
            n_clusters=target_k,
            linkage=linkage_method,
            min_periods=min_periods,
        )
        evaluation = evaluate_partition(
            hc,
            labels,
            detector=detector,
            time_index=normalized_series.index,
            tolerance_steps=tolerance_steps,
        )
        run_rows.append(
            {"seed": None, "linkage": linkage_method, **evaluation.summary,
             "method": f"hierarchical_{linkage_method}"}
        )
        detail_frames.append(
            evaluation.cluster_metrics.assign(seed=None, linkage=linkage_method)
        )

    for seed in random_seeds:
        random_result = random_aggregation_baseline(
            normalized_series,
            n_clusters=target_k,
            random_state=int(seed),
        )
        evaluation = evaluate_partition(
            random_result,
            labels,
            detector=detector,
            time_index=normalized_series.index,
            tolerance_steps=tolerance_steps,
        )
        run_rows.append(
            {"seed": int(seed), "linkage": None, **evaluation.summary}
        )
        detail_frames.append(
            evaluation.cluster_metrics.assign(seed=int(seed), linkage=None)
        )

    runs = pd.DataFrame(run_rows)
    details = pd.concat(detail_frames, ignore_index=True) if detail_frames else pd.DataFrame()
    summary = _summary_by_method(runs)

    return ExperimentResults(
        runs=runs,
        cluster_details=details,
        summary=summary,
        pairwise_result=pairwise,
    )


def save_experiment_results(
    results: ExperimentResults,
    output_dir: str | None = None,
    *,
    prefix: str = "pairwise_experiment",
) -> dict[str, str]:
    """Save run-level, cluster-level and summary tables as CSV files."""
    from pathlib import Path

    directory = Path(output_dir or ".")
    directory.mkdir(parents=True, exist_ok=True)

    paths = {
        "runs": directory / f"{prefix}_runs.csv",
        "cluster_details": directory / f"{prefix}_cluster_details.csv",
        "summary": directory / f"{prefix}_summary.csv",
        "pairwise_history": directory / f"{prefix}_pairwise_history.csv",
        "pairwise_membership": directory / f"{prefix}_pairwise_membership.csv",
    }

    results.runs.to_csv(paths["runs"], index=False)
    results.cluster_details.to_csv(paths["cluster_details"], index=False)
    results.summary.to_csv(paths["summary"], index=False)
    results.pairwise_result.history.to_csv(paths["pairwise_history"], index=False)
    results.pairwise_result.final_membership().to_csv(
        paths["pairwise_membership"], index=False
    )

    return {name: str(path) for name, path in paths.items()}
