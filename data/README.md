# Data

The `synthetic/` directory contains the seven controlled synthetic scenarios used in the study.

For each scenario:
- `*_series.csv`: one row per series and one column per time point;
- `*_labels.csv`: injected anomaly point labels (1 = anomalous, 0 = non-anomalous);
- `*_events.csv`: event-level descriptions, including event type, start and duration;
- `*_metadata.csv`: series group, pair and scale metadata;
- `*_sparse_intervals.csv`: missing or zero intervals, where applicable.

`manifest.json` records the generation seed, dimensions and scenario definitions. The data can be regenerated with `scripts/generate_synthetic_data.py`.
