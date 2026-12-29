"""
Anomaly-preservation metrics for Pairwise Aggregation.

The operational comparison is between:
- reference anomalies: union of anomaly timestamps from the original members;
- detected anomalies: anomaly timestamps detected on the aggregated profile.

Default matching is exact timestamp matching. An optional tolerance in sample
steps is provided for sensitivity analysis. Tolerance matching is one-to-one:
a reference event can match at most one detected event and vice versa.

Empty-set convention
--------------------
- reference empty and detected empty: Precision = Recall = F1 = 1.
- reference non-empty and detected empty: Precision = Recall = F1 = 0.
- reference empty and detected non-empty: Precision = Recall = F1 = 0.

The empty/empty convention treats preservation as perfect when there are no
anomalies to preserve and no anomalies are introduced. This convention should
be stated explicitly in the article.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Iterable, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PreservationMetrics:
    """Counts and anomaly-preservation metrics for one comparison."""

    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float
    n_reference: int
    n_detected: int
    tolerance_steps: int


def union_anomaly_sets(
    anomaly_sets: Iterable[Iterable[Hashable]],
) -> set[Hashable]:
    """
    Return the union of anomaly timestamps from multiple original series.

    Parameters
    ----------
    anomaly_sets:
        Iterable of timestamp collections, one collection per original series.

    Returns
    -------
    set
        Unique anomaly timestamps across all supplied series.
    """
    union: set[Hashable] = set()
    for anomalies in anomaly_sets:
        if anomalies is None:
            continue
        union.update(anomalies)
    return union


def _validate_anomaly_values(values: Iterable[Hashable], name: str) -> set:
    if values is None:
        raise TypeError(f"`{name}` cannot be None; use an empty iterable.")
    try:
        result = set(values)
    except TypeError as exc:
        raise TypeError(f"`{name}` must be an iterable of hashable timestamps.") from exc

    if any(pd.isna(value) for value in result):
        raise ValueError(f"`{name}` contains a missing/NaT timestamp.")
    return result


def _exact_counts(reference: set, detected: set) -> tuple[int, int, int]:
    tp = len(reference.intersection(detected))
    fp = len(detected.difference(reference))
    fn = len(reference.difference(detected))
    return tp, fp, fn


def _tolerant_counts(
    reference: set,
    detected: set,
    *,
    time_index: Sequence,
    tolerance_steps: int,
) -> tuple[int, int, int]:
    """
    One-to-one timestamp matching within a positional sample-step tolerance.

    A greedy nearest-neighbour matching is used. Detected events are processed
    in chronological/index order; each is matched to the nearest still-
    unmatched reference event within tolerance. Ties are resolved by the
    earlier reference position.
    """
    index = pd.Index(time_index)
    if not index.is_unique:
        raise ValueError("`time_index` must contain unique timestamps.")

    position = {timestamp: i for i, timestamp in enumerate(index)}
    unknown = (reference | detected).difference(position)
    if unknown:
        sample = list(unknown)[:5]
        raise ValueError(
            "All anomaly timestamps must occur in `time_index`. "
            f"Examples not found: {sample}"
        )

    ref_positions = sorted(position[t] for t in reference)
    det_positions = sorted(position[t] for t in detected)

    unmatched_ref = set(ref_positions)
    tp = 0

    for det_pos in det_positions:
        eligible = [
            ref_pos
            for ref_pos in unmatched_ref
            if abs(ref_pos - det_pos) <= tolerance_steps
        ]
        if not eligible:
            continue

        best_ref = min(
            eligible,
            key=lambda ref_pos: (abs(ref_pos - det_pos), ref_pos),
        )
        unmatched_ref.remove(best_ref)
        tp += 1

    fp = len(detected) - tp
    fn = len(reference) - tp
    return tp, fp, fn


def metrics_from_counts(
    true_positives: int,
    false_positives: int,
    false_negatives: int,
    *,
    n_reference: int | None = None,
    n_detected: int | None = None,
    tolerance_steps: int = 0,
) -> PreservationMetrics:
    """Calculate Precision, Recall and F1 from TP, FP and FN counts."""
    tp = int(true_positives)
    fp = int(false_positives)
    fn = int(false_negatives)

    if min(tp, fp, fn) < 0:
        raise ValueError("TP, FP and FN must be non-negative.")

    if n_reference is None:
        n_reference = tp + fn
    if n_detected is None:
        n_detected = tp + fp

    if n_reference == 0 and n_detected == 0:
        precision = recall = f1 = 1.0
    elif n_reference == 0 or n_detected == 0:
        precision = recall = f1 = 0.0
    else:
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        denom = precision + recall
        f1 = 2 * precision * recall / denom if denom else 0.0

    return PreservationMetrics(
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        n_reference=int(n_reference),
        n_detected=int(n_detected),
        tolerance_steps=int(tolerance_steps),
    )


def evaluate_preservation(
    reference_anomalies: Iterable[Hashable],
    detected_anomalies: Iterable[Hashable],
    *,
    time_index: Sequence | None = None,
    tolerance_steps: int = 0,
) -> PreservationMetrics:
    """
    Evaluate preservation of anomaly timestamps.

    Parameters
    ----------
    reference_anomalies:
        Reference anomaly timestamps, typically the union of the original
        member-series anomaly timestamps.
    detected_anomalies:
        Anomaly timestamps detected in the aggregated profile.
    time_index:
        Complete ordered time index. Required when `tolerance_steps > 0`.
    tolerance_steps:
        Maximum positional distance, in observations, for a match.
        Default 0 means exact timestamp matching.

    Returns
    -------
    PreservationMetrics
        TP, FP, FN, Precision, Recall, F1, and set sizes.
    """
    if not isinstance(tolerance_steps, int) or tolerance_steps < 0:
        raise ValueError("`tolerance_steps` must be a non-negative integer.")

    reference = _validate_anomaly_values(
        reference_anomalies, "reference_anomalies"
    )
    detected = _validate_anomaly_values(
        detected_anomalies, "detected_anomalies"
    )

    if tolerance_steps == 0:
        tp, fp, fn = _exact_counts(reference, detected)
    else:
        if time_index is None:
            raise ValueError(
                "`time_index` is required when `tolerance_steps` is positive."
            )
        tp, fp, fn = _tolerant_counts(
            reference,
            detected,
            time_index=time_index,
            tolerance_steps=tolerance_steps,
        )

    return metrics_from_counts(
        tp,
        fp,
        fn,
        n_reference=len(reference),
        n_detected=len(detected),
        tolerance_steps=tolerance_steps,
    )


def metrics_to_dict(metrics: PreservationMetrics) -> dict:
    """Convert a PreservationMetrics instance to a flat dictionary."""
    return {
        "TP": metrics.true_positives,
        "FP": metrics.false_positives,
        "FN": metrics.false_negatives,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "n_reference": metrics.n_reference,
        "n_detected": metrics.n_detected,
        "tolerance_steps": metrics.tolerance_steps,
    }
