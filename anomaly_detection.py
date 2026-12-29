"""
Matrix Profile anomaly detection and event representation.

The detector processes each contiguous finite segment independently. Missing
values are never silently imputed and a Matrix Profile window is never allowed
to cross a missing interval.

Default detector:
    STUMPY's exact STUMP implementation, using the first Matrix Profile
    column (nearest-neighbour distance) and a mean + z_threshold * population
    standard deviation rule.

The module is deliberately callable: MatrixProfileDetector(series) returns
the representative timestamps of detected events, which is the interface
expected by algorithm.py. Use .detect(series) when the full event records and
profile diagnostics are required.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Callable, Literal

import numpy as np
import pandas as pd


EventMapping = Literal["start", "center", "end"]
ProfileFunction = Callable[[np.ndarray, int], np.ndarray]


@dataclass(frozen=True)
class AnomalyEvent:
    """A contiguous event formed by one or more overlapping anomalous windows."""

    start: object
    end: object
    timestamp: object
    score: float
    n_windows: int
    segment_id: int


@dataclass
class SegmentDetection:
    """Diagnostics for one contiguous finite segment."""

    segment_id: int
    start: object
    end: object
    n_observations: int
    n_subsequences: int
    threshold: float
    score_mean: float
    score_std: float
    n_flagged_windows: int


@dataclass
class AnomalyDetectionResult:
    """Complete anomaly detection output for one time series."""

    events: list[AnomalyEvent]
    segments: list[SegmentDetection]
    window_length: int
    threshold_multiplier: float
    event_mapping: EventMapping
    profile_scores: pd.Series

    @property
    def anomaly_timestamps(self) -> set:
        """Representative timestamp of each event."""
        return {event.timestamp for event in self.events}

    def events_frame(self) -> pd.DataFrame:
        """Return event records as a tabular representation."""
        columns = ["start", "end", "timestamp", "score", "n_windows", "segment_id"]
        return pd.DataFrame([asdict(event) for event in self.events], columns=columns)

    def segments_frame(self) -> pd.DataFrame:
        """Return per-segment diagnostics."""
        columns = [
            "segment_id", "start", "end", "n_observations",
            "n_subsequences", "threshold", "score_mean", "score_std",
            "n_flagged_windows",
        ]
        return pd.DataFrame([asdict(segment) for segment in self.segments], columns=columns)


def _default_profile_function(
    values: np.ndarray,
    window_length: int,
    *,
    normalize: bool = False,
) -> np.ndarray:
    """Compute an exact STUMPY Matrix Profile with explicit local normalization."""
    try:
        import stumpy
    except ImportError as exc:
        raise ImportError(
            "STUMPY is required for Matrix Profile detection. Install it with "
            "`pip install stumpy`, or provide `profile_function` for testing "
            "or an alternative Matrix Profile implementation."
        ) from exc

    result = stumpy.stump(values, m=window_length, normalize=normalize)
    return np.asarray(result[:, 0], dtype=float)


def _validate_profile(values: np.ndarray, expected_length: int) -> np.ndarray:
    scores = np.asarray(values, dtype=float).reshape(-1)
    if len(scores) != expected_length:
        raise ValueError(
            "The profile function returned "
            f"{len(scores)} scores; expected {expected_length}."
        )
    return scores


def _contiguous_finite_segments(series: pd.Series) -> list[tuple[int, int]]:
    """Return half-open positional intervals of contiguous non-missing values."""
    valid = np.isfinite(series.to_numpy(dtype=float))
    segments = []
    start = None

    for position, is_valid in enumerate(valid):
        if is_valid and start is None:
            start = position
        elif not is_valid and start is not None:
            segments.append((start, position))
            start = None

    if start is not None:
        segments.append((start, len(valid)))

    return segments


def _representative_timestamp(
    index: pd.Index,
    start_pos: int,
    end_pos: int,
    mapping: EventMapping,
):
    if mapping == "start":
        return index[start_pos]
    if mapping == "end":
        return index[end_pos]
    if mapping == "center":
        return index[(start_pos + end_pos) // 2]
    raise ValueError("`event_mapping` must be 'start', 'center', or 'end'.")


def _merge_flagged_windows(
    flagged_positions: np.ndarray,
    scores: np.ndarray,
    index: pd.Index,
    *,
    segment_id: int,
    event_mapping: EventMapping,
) -> list[AnomalyEvent]:
    """
    Merge overlapping flagged subsequences into event intervals.

    Each flagged profile position i corresponds to the original-data window
    [i, i + window_length - 1]. Adjacent/overlapping windows are combined.
    """
    if len(flagged_positions) == 0:
        return []

    # Each item is [start position, end position inclusive, max score, count].
    windows = [
        [int(pos), int(pos), float(scores[pos]), 1]
        for pos in flagged_positions
    ]
    windows.sort(key=lambda item: item[0])

    # The caller expands profile positions into original-window intervals.
    # This function is replaced by _events_from_flagged_windows below.
    raise RuntimeError("Internal helper should not be called directly.")


def _events_from_flagged_windows(
    flagged_positions: np.ndarray,
    scores: np.ndarray,
    index: pd.Index,
    *,
    window_length: int,
    segment_offset: int,
    segment_id: int,
    event_mapping: EventMapping,
) -> list[AnomalyEvent]:
    if len(flagged_positions) == 0:
        return []

    intervals = []
    for pos in flagged_positions:
        start = int(pos) + segment_offset
        end = start + window_length - 1
        intervals.append((start, end, float(scores[pos])))

    intervals.sort(key=lambda item: item[0])
    merged = []

    for start, end, score in intervals:
        if not merged or start > merged[-1][1] + 1:
            merged.append([start, end, score, 1])
        else:
            merged[-1][1] = max(merged[-1][1], end)
            merged[-1][2] = max(merged[-1][2], score)
            merged[-1][3] += 1

    events = []
    for start, end, score, count in merged:
        representative = _representative_timestamp(
            index, start, end, event_mapping
        )
        events.append(
            AnomalyEvent(
                start=index[start],
                end=index[end],
                timestamp=representative,
                score=float(score),
                n_windows=int(count),
                segment_id=segment_id,
            )
        )
    return events


class MatrixProfileDetector:
    """
    Matrix Profile detector with explicit missing-data and event-mapping rules.

    Parameters
    ----------
    window_length:
        Subsequence length m, expressed in observations.
    threshold_multiplier:
        Number of population standard deviations above the mean used by the
        adaptive threshold. Retained for backward compatibility.
    normalize:
        Whether STUMPY z-normalizes each subsequence internally. The main
        configuration for level/scale anomalies is False.
    fixed_threshold:
        Optional externally calibrated Matrix Profile threshold. When set,
        this value is applied to every finite segment. It must be calibrated
        on independent normal data processed with the same preprocessing,
        window length, aggregation operator, and cluster size.
    event_mapping:
        Timestamp returned for each merged event: "start" (default), "center",
        or "end". Event start and end are always retained in the event record.
    min_segment_length:
        Minimum finite segment length. Default is 2 * window_length, ensuring
        at least two subsequences can be compared. A segment shorter than this
        is skipped and reported only by omission from segment diagnostics.
    profile_function:
        Optional callable(values, window_length) -> one-dimensional profile.
        If omitted, STUMPY's exact STUMP implementation is used.
    """

    def __init__(
        self,
        window_length: int = 24,
        threshold_multiplier: float = 3.0,
        event_mapping: EventMapping = "start",
        min_segment_length: int | None = None,
        profile_function: ProfileFunction | None = None,
        normalize: bool = False,
        fixed_threshold: float | None = None,
    ):
        if not isinstance(window_length, int) or window_length < 3:
            raise ValueError("`window_length` must be an integer >= 3.")
        if threshold_multiplier < 0:
            raise ValueError("`threshold_multiplier` must be non-negative.")
        if event_mapping not in {"start", "center", "end"}:
            raise ValueError(
                "`event_mapping` must be 'start', 'center', or 'end'."
            )

        if min_segment_length is None:
            min_segment_length = 2 * window_length
        if not isinstance(min_segment_length, int) or min_segment_length < window_length:
            raise ValueError(
                "`min_segment_length` must be an integer >= window_length."
            )

        self.window_length = window_length
        self.threshold_multiplier = float(threshold_multiplier)
        self.event_mapping = event_mapping
        if fixed_threshold is not None and (
            not np.isfinite(fixed_threshold) or fixed_threshold < 0
        ):
            raise ValueError("`fixed_threshold` must be a finite non-negative number or None.")

        self.min_segment_length = min_segment_length
        self.normalize = bool(normalize)
        self.fixed_threshold = (
            None if fixed_threshold is None else float(fixed_threshold)
        )
        if profile_function is None:
            self.profile_function = lambda values, m: _default_profile_function(
                values, m, normalize=self.normalize
            )
        else:
            self.profile_function = profile_function

    def detect(self, series: pd.Series) -> AnomalyDetectionResult:
        """Detect anomalies and return event-level and segment-level details."""
        if not isinstance(series, pd.Series):
            raise TypeError("`series` must be a pandas Series.")
        if not series.index.is_unique:
            raise ValueError("The series index must be unique.")
        if not series.index.is_monotonic_increasing:
            raise ValueError("The series index must be sorted in ascending order.")

        numeric = pd.to_numeric(series, errors="coerce").astype(float)
        numeric = numeric.replace([np.inf, -np.inf], np.nan)

        all_events: list[AnomalyEvent] = []
        segment_records: list[SegmentDetection] = []
        profile_values = np.full(len(numeric), np.nan, dtype=float)

        for segment_id, (start, stop) in enumerate(
            _contiguous_finite_segments(numeric), start=1
        ):
            segment = numeric.iloc[start:stop]
            values = segment.to_numpy(dtype=float)

            if len(values) < self.min_segment_length:
                continue

            raw_scores = self.profile_function(values, self.window_length)
            expected = len(values) - self.window_length + 1
            scores = _validate_profile(raw_scores, expected)

            finite_scores = np.isfinite(scores)
            if not finite_scores.any():
                continue

            score_mean = float(np.mean(scores[finite_scores]))
            score_std = float(np.std(scores[finite_scores], ddof=0))
            threshold = (
                self.fixed_threshold
                if self.fixed_threshold is not None
                else score_mean + self.threshold_multiplier * score_std
            )

            flagged = np.flatnonzero(finite_scores & (scores > threshold))

            # Store each subsequence score at its start position in the
            # original index; the remaining positions are intentionally NaN.
            profile_values[start:start + expected] = scores

            events = _events_from_flagged_windows(
                flagged,
                scores,
                numeric.index,
                window_length=self.window_length,
                segment_offset=start,
                segment_id=segment_id,
                event_mapping=self.event_mapping,
            )
            all_events.extend(events)

            segment_records.append(
                SegmentDetection(
                    segment_id=segment_id,
                    start=segment.index[0],
                    end=segment.index[-1],
                    n_observations=len(segment),
                    n_subsequences=expected,
                    threshold=threshold,
                    score_mean=score_mean,
                    score_std=score_std,
                    n_flagged_windows=len(flagged),
                )
            )

        score_series = pd.Series(
            profile_values,
            index=numeric.index,
            name="matrix_profile_score",
        )

        return AnomalyDetectionResult(
            events=all_events,
            segments=segment_records,
            window_length=self.window_length,
            threshold_multiplier=self.threshold_multiplier,
            event_mapping=self.event_mapping,
            profile_scores=score_series,
        )

    def __call__(self, series: pd.Series) -> set:
        """Return event representative timestamps for algorithm.py."""
        return self.detect(series).anomaly_timestamps


class ClusterSizeCalibratedDetector:
    """
    Matrix Profile detector with a threshold calibrated for each cluster size.

    Parameters
    ----------
    thresholds:
        Mapping from number of original series represented by a profile to a
        fixed Matrix Profile score threshold. A threshold must be supplied
        for every cluster size encountered by the aggregation algorithm.
    Other parameters:
        Passed to MatrixProfileDetector. `fixed_threshold` is controlled by
        the mapping and must not be supplied separately.

    Notes
    -----
    The ordinary callable interface defaults to cluster_size=1 for backward
    compatibility. Pairwise Aggregation and external evaluation call
    `detect_for_cluster_size` when this method is available, so candidate and
    final aggregates use the threshold corresponding to their membership size.
    """

    def __init__(
        self,
        thresholds: dict[int, float],
        *,
        window_length: int = 24,
        threshold_multiplier: float = 3.0,
        event_mapping: EventMapping = "start",
        min_segment_length: int | None = None,
        profile_function: ProfileFunction | None = None,
        normalize: bool = False,
    ):
        if not isinstance(thresholds, dict) or not thresholds:
            raise ValueError("`thresholds` must be a non-empty dict.")
        validated = {}
        for key, value in thresholds.items():
            if isinstance(key, bool) or not isinstance(key, int) or key < 1:
                raise ValueError("Threshold keys must be positive integer cluster sizes.")
            numeric = float(value)
            if not np.isfinite(numeric) or numeric < 0:
                raise ValueError("Threshold values must be finite and non-negative.")
            validated[key] = numeric

        self.thresholds = dict(sorted(validated.items()))
        self.window_length = window_length
        self.threshold_multiplier = threshold_multiplier
        self.event_mapping = event_mapping
        self.min_segment_length = min_segment_length
        self.profile_function = profile_function
        self.normalize = normalize

    def threshold_for(self, cluster_size: int) -> float:
        """Return the calibrated threshold for a cluster size."""
        if isinstance(cluster_size, bool) or not isinstance(cluster_size, int):
            raise TypeError("`cluster_size` must be a positive integer.")
        if cluster_size not in self.thresholds:
            raise ValueError(
                f"No calibrated threshold for cluster_size={cluster_size}. "
                f"Available sizes: {list(self.thresholds)}."
            )
        return self.thresholds[cluster_size]

    def detect_result_for_cluster_size(
        self, series: pd.Series, cluster_size: int
    ) -> AnomalyDetectionResult:
        """Return full detection diagnostics using the size-specific threshold."""
        detector = MatrixProfileDetector(
            window_length=self.window_length,
            threshold_multiplier=self.threshold_multiplier,
            event_mapping=self.event_mapping,
            min_segment_length=self.min_segment_length,
            profile_function=self.profile_function,
            normalize=self.normalize,
            fixed_threshold=self.threshold_for(cluster_size),
        )
        return detector.detect(series)

    def detect_for_cluster_size(self, series: pd.Series, cluster_size: int) -> set:
        """Return event timestamps using the size-specific threshold."""
        return self.detect_result_for_cluster_size(
            series, cluster_size
        ).anomaly_timestamps

    def __call__(self, series: pd.Series) -> set:
        """Backward-compatible callable interface, using the singleton threshold."""
        return self.detect_for_cluster_size(series, cluster_size=1)
