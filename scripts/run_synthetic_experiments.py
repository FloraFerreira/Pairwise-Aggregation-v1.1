"""Run Pairwise Aggregation on the seven supplied synthetic scenarios.

Run from the repository root:
    python scripts/run_synthetic_experiments.py
"""
from pathlib import Path
import json
import pandas as pd
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from preprocessing import zscore_original_series
from anomaly_detection import ClusterSizeCalibratedDetector
from algorithm import run_pairwise_aggregation
from evaluation import evaluate_pairwise_result


DATA_DIR = ROOT / "data" / "synthetic"
CONFIG_PATH = ROOT / "configs" / "synthetic_main.json"
OUTPUT_DIR = ROOT / "results" / "reproduced"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def read_matrix(path):
    frame = pd.read_csv(path).set_index("series_id")
    frame.columns = pd.Index([int(value) for value in frame.columns], name="time")
    return frame


def main():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    detector_config = config["detector"]
    detector = ClusterSizeCalibratedDetector(
        thresholds={
            int(size): float(value)
            for size, value in detector_config["thresholds_by_cluster_size"].items()
        },
        window_length=int(detector_config["window_length"]),
        normalize=bool(detector_config["normalize"]),
        event_mapping=detector_config["event_mapping"],
    )

    summaries = []
    for scenario in json.loads(
        (DATA_DIR / "manifest.json").read_text(encoding="utf-8")
    )["scenarios"]:
        raw = read_matrix(DATA_DIR / f"{scenario}_series.csv").T.sort_index()
        label_frame = read_matrix(DATA_DIR / f"{scenario}_labels.csv").reindex(
            index=raw.columns, columns=raw.index
        )
        prepared = zscore_original_series(raw)

        result = run_pairwise_aggregation(
            prepared.normalized,
            detector=detector,
            correlation_threshold=float(config["similarity"]["correlation_threshold"]),
            f1_threshold=float(config["preservation"]["f1_threshold"]),
            min_periods=int(config["similarity"]["min_periods"]),
            tolerance_steps=int(config["preservation"]["event_matching_tolerance_steps"]),
            aggregation_operator=config["aggregation"]["operator"],
            max_cluster_size=int(config["aggregation"]["max_cluster_size"]),
        )

        injected = {
            str(series_id): set(
                label_frame.columns[label_frame.loc[series_id].fillna(0).astype(bool)]
            )
            for series_id in label_frame.index
        }
        evaluation = evaluate_pairwise_result(
            result,
            injected,
            detector=detector,
            time_index=prepared.normalized.index,
            tolerance_steps=int(config["preservation"]["event_matching_tolerance_steps"]),
        )

        summary = dict(evaluation.summary)
        summary.update({
            "scenario": scenario,
            "n_initial_series": result.n_initial_series,
            "n_final_clusters": result.n_final_clusters,
            "reduction_ratio": result.reduction_ratio,
        })
        summaries.append(summary)
        result.history.to_csv(OUTPUT_DIR / f"{scenario}_merge_history.csv", index=False)
        result.final_membership().to_csv(
            OUTPUT_DIR / f"{scenario}_cluster_membership.csv", index=False
        )
        evaluation.cluster_metrics.to_csv(
            OUTPUT_DIR / f"{scenario}_cluster_metrics.csv", index=False
        )

    pd.DataFrame(summaries).to_csv(
        OUTPUT_DIR / "seven_scenario_summary.csv", index=False
    )
    print(f"Results saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
