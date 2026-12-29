"""
Central experimental configuration for the Pairwise Aggregation project.

The defaults encode the methodological decisions already made:
- signed Pearson correlation;
- z-score each original series once;
- sum normalized profiles without re-standardizing aggregates;
- operational merge acceptance based on F1 >= 0.90;
- Matrix Profile with a 24-observation window and mean + 3*SD threshold.

IMPORTANT:
`correlation_threshold=0.80` is a provisional starting value for experiments,
not a scientifically established optimum. It must be studied in sensitivity
experiments and reported transparently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence


LinkageMethod = Literal["single", "complete", "average", "weighted"]
EventMapping = Literal["start", "center", "end"]


@dataclass(frozen=True)
class PreprocessingConfig:
    """Preprocessing of original time series."""

    join: Literal["outer", "inner"] = "outer"
    min_observations: int = 2
    zscore_ddof: int = 0
    constant_tolerance: float = 1e-12
    min_correlation_periods: int = 3

    def __post_init__(self) -> None:
        if self.join not in {"outer", "inner"}:
            raise ValueError("join must be 'outer' or 'inner'.")
        if self.min_observations < 2:
            raise ValueError("min_observations must be >= 2.")
        if self.zscore_ddof < 0:
            raise ValueError("zscore_ddof must be >= 0.")
        if self.constant_tolerance < 0:
            raise ValueError("constant_tolerance must be non-negative.")
        if self.min_correlation_periods < 2:
            raise ValueError("min_correlation_periods must be >= 2.")


@dataclass(frozen=True)
class DetectorConfig:
    """Matrix Profile anomaly detector settings."""

    window_length: int = 24
    threshold_multiplier: float = 3.0
    event_mapping: EventMapping = "start"
    min_segment_length: int | None = None
    normalize: bool = False
    fixed_threshold: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.window_length, int) or self.window_length < 3:
            raise ValueError("window_length must be an integer >= 3.")
        if self.threshold_multiplier < 0:
            raise ValueError("threshold_multiplier must be non-negative.")
        if self.event_mapping not in {"start", "center", "end"}:
            raise ValueError("event_mapping must be 'start', 'center', or 'end'.")
        if self.fixed_threshold is not None:
            import math
            if not math.isfinite(self.fixed_threshold) or self.fixed_threshold < 0:
                raise ValueError("fixed_threshold must be finite and non-negative.")
        if self.min_segment_length is not None:
            if (
                not isinstance(self.min_segment_length, int)
                or self.min_segment_length < self.window_length
            ):
                raise ValueError(
                    "min_segment_length must be None or an integer "
                    ">= window_length."
                )

    def to_kwargs(self) -> dict:
        """Keyword arguments accepted by MatrixProfileDetector."""
        return {
            "window_length": self.window_length,
            "threshold_multiplier": self.threshold_multiplier,
            "event_mapping": self.event_mapping,
            "min_segment_length": self.min_segment_length,
            "normalize": self.normalize,
            "fixed_threshold": self.fixed_threshold,
        }


@dataclass(frozen=True)
class PairwiseConfig:
    """Settings specific to the proposed Pairwise Aggregation algorithm."""

    correlation_method: Literal["pearson"] = "pearson"
    use_absolute_correlation: bool = False
    aggregation_method: Literal["zscore_sum"] = "zscore_sum"
    aggregation_operator: Literal["sum", "sum_abs"] = "sum"
    renormalize_after_merge: bool = False
    preservation_metric: Literal["f1"] = "f1"
    correlation_threshold: float = 0.80
    f1_threshold: float = 0.90
    min_periods: int = 3
    id_prefix: str = "C"
    merged_id_prefix: str = "M"

    def __post_init__(self) -> None:
        if self.correlation_method != "pearson":
            raise ValueError("The current implementation supports Pearson only.")
        if self.aggregation_method != "zscore_sum":
            raise ValueError("The current implementation supports zscore_sum only.")
        if self.aggregation_operator not in {"sum", "sum_abs"}:
            raise ValueError("aggregation_operator must be 'sum' or 'sum_abs'.")
        if self.preservation_metric != "f1":
            raise ValueError("The current implementation supports F1 preservation only.")
        if self.use_absolute_correlation:
            raise ValueError(
                "The main configuration uses signed Pearson correlation. "
                "Absolute correlation should be tested as a separate ablation."
            )
        if self.renormalize_after_merge:
            raise ValueError(
                "Aggregated profiles must not be re-standardized in the main method."
            )
        if not -1.0 <= self.correlation_threshold <= 1.0:
            raise ValueError("correlation_threshold must be between -1 and 1.")
        if not 0.0 <= self.f1_threshold <= 1.0:
            raise ValueError("f1_threshold must be between 0 and 1.")
        if self.min_periods < 2:
            raise ValueError("min_periods must be >= 2.")
        if not self.id_prefix or not self.merged_id_prefix:
            raise ValueError("Cluster ID prefixes must be non-empty.")

    def to_kwargs(self) -> dict:
        """Keyword arguments accepted by run_pairwise_aggregation."""
        return {
            "correlation_threshold": self.correlation_threshold,
            "f1_threshold": self.f1_threshold,
            "min_periods": self.min_periods,
            "aggregation_operator": self.aggregation_operator,
            "id_prefix": self.id_prefix,
            "merged_id_prefix": self.merged_id_prefix,
        }


@dataclass(frozen=True)
class EvaluationConfig:
    """External evaluation settings."""

    tolerance_steps: int = 0
    report_macro_metrics: bool = True
    report_micro_metrics: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.tolerance_steps, int) or self.tolerance_steps < 0:
            raise ValueError("tolerance_steps must be a non-negative integer.")
        if not self.report_macro_metrics and not self.report_micro_metrics:
            raise ValueError("At least one of macro or micro metrics must be reported.")


@dataclass(frozen=True)
class ExperimentConfig:
    """Repeated-run and baseline experiment design."""

    scenarios: tuple[str, ...] = ("S1", "S2", "S3", "S4", "S5", "S6", "S7")
    random_seeds: tuple[int, ...] = tuple(range(30))
    linkage_methods: tuple[LinkageMethod, ...] = (
        "single", "complete", "average", "weighted"
    )
    min_periods: int = 3
    output_dir: str = "results"
    result_prefix: str = "pairwise"

    def __post_init__(self) -> None:
        if not self.scenarios or len(set(self.scenarios)) != len(self.scenarios):
            raise ValueError("scenarios must be non-empty and unique.")
        if not self.random_seeds:
            raise ValueError("At least one random seed is required.")
        if len(set(self.random_seeds)) != len(self.random_seeds):
            raise ValueError("random_seeds must be unique.")
        if any(not isinstance(seed, int) for seed in self.random_seeds):
            raise ValueError("All random seeds must be integers.")
        allowed = {"single", "complete", "average", "weighted"}
        if not self.linkage_methods or not set(self.linkage_methods) <= allowed:
            raise ValueError("Invalid or empty linkage_methods.")
        if self.min_periods < 2:
            raise ValueError("min_periods must be >= 2.")
        if not self.output_dir or not self.result_prefix:
            raise ValueError("output_dir and result_prefix must be non-empty.")

    def to_evaluation_kwargs(self) -> dict:
        """Arguments shared with run_experiment_suite."""
        return {
            "linkage_methods": self.linkage_methods,
            "random_seeds": self.random_seeds,
            "min_periods": self.min_periods,
        }


@dataclass(frozen=True)
class ProjectConfig:
    """Top-level configuration grouping all experimental settings."""

    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    pairwise: PairwiseConfig = field(default_factory=PairwiseConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)

    def summary(self) -> dict:
        """Flatten the active settings for logging and reproducibility."""
        return {
            "preprocessing": vars(self.preprocessing),
            "detector": vars(self.detector),
            "pairwise": vars(self.pairwise),
            "evaluation": vars(self.evaluation),
            "experiment": {
                **vars(self.experiment),
                "random_seeds": list(self.experiment.random_seeds),
                "scenarios": list(self.experiment.scenarios),
                "linkage_methods": list(self.experiment.linkage_methods),
            },
        }


def default_config() -> ProjectConfig:
    """Return a fresh instance of the project's baseline configuration."""
    return ProjectConfig()
