# Pairwise Aggregation v1.1

Reproducibility materials for the paper **“Pairwise Aggregation of Multiple Time Series for Anomaly Detection”**.

This repository contains the Python implementation, the controlled synthetic datasets and their injected anomaly labels, the experiment configuration, selected result tables, and tests.

## Repository contents

- `algorithm.py`, `aggregation.py`, `similarity.py`: bottom-up pairwise aggregation and candidate selection.
- `preservation.py`: event matching and anomaly-preservation metrics.
- `anomaly_detection.py`: Matrix Profile detection using STUMPY and cluster-size-specific thresholds.
- `preprocessing.py`: one-time Z-score standardisation of each original series.
- `baselines.py`: constrained hierarchical and random aggregation baselines.
- `evaluation.py`: evaluation against independently injected anomaly labels.
- `configs/`: main experimental configuration.
- `calibration_cluster_thresholds/`: calibrated thresholds and calibration provenance.
- `data/synthetic/`: seven synthetic scenarios, event labels, event metadata and manifest.
- `results/synthetic/`: selected result tables reported or used in the experimental analysis.
- `scripts/`: scripts to regenerate the synthetic data and run the seven-scenario experiment.
- `tests/`: unit and integration tests.

## Method configuration

The main configuration is `configs/synthetic_main.json`:

- 30 univariate time series and 504 hourly observations per synthetic scenario;
- one Z-score standardisation per original series; no re-standardisation after aggregation;
- signed Pearson correlation, with a threshold of 0.80;
- pointwise summation;
- Matrix Profile window length 5, using STUMPY with `normalize=False`;
- cluster-size-specific Q95 thresholds calibrated from 2,000 replicates;
- merge acceptance threshold of F1 >= 0.90;
- event-matching tolerance of one observation;
- maximum cluster size of 8.

The calibrated thresholds are specific to the documented synthetic calibration design and should not be treated as universal.

## Installation

Python 3.10 or later is recommended.

```bash
python -m pip install -r requirements.txt
```

## Run tests

From the repository root:

```bash
python -m pytest -q
```

## Regenerate the synthetic datasets

The supplied data were generated with seed `20261211`.

```bash
python scripts/generate_synthetic_data.py --output-dir data/synthetic --seed 20261211
```

The script generates seven scenarios and saves, for each scenario, the series, injected point labels, event descriptions, series metadata and sparse-interval metadata.

## Run the seven-scenario experiment

```bash
python scripts/run_synthetic_experiments.py
```

The script reads the supplied data and configuration and writes merge histories, cluster memberships and external evaluation metrics to `results/reproduced/`.

## Multi-seed experiments

The multi-seed results for S1 and S5 are supplied in `results/synthetic/`. They summarise 30 independent data-generation seeds per scenario. Random aggregation was repeated 20 times within each data seed; those repetitions were averaged within seed before calculating seed-level summaries and confidence intervals.

The multi-seed result tables are included for transparency. The script `run_synthetic_experiments.py` reproduces the seven-scenario single-seed experiment; it does not regenerate the multi-seed comparison tables.

## Financial transaction dataset

The financial transaction data are not redistributed in this repository. Please obtain the public dataset from its original Kaggle source and follow the preprocessing description in the paper. No private or restricted transaction records are included here.

## Interpretation and limitations

The operational merge criterion compares Matrix Profile events detected in the original member series with events detected in a candidate aggregate. These detector-derived events are an operational reference, not independent ground truth. The injected anomaly labels are used separately for external evaluation.

The method is greedy and does not guarantee a global optimum or perfect preservation of all anomalies. Similarities are recomputed after each accepted merge. Missing values are not imputed; pointwise aggregation propagates missing values whenever any member is missing.

## Citation

If you use this code or data, please cite the associated paper:

> Flora Ferreira et al., “Pairwise Aggregation of Multiple Time Series for Anomaly Detection”, [publication details to be added].

## Language

Code comments, docstrings and repository documentation are provided in English.
