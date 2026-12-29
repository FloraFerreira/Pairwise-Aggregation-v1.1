"""Generate the seven controlled synthetic scenarios used in the study.

Run from the repository root:
    python scripts/generate_synthetic_data.py --output-dir data/synthetic --seed 20261211
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

SEED = 20261211
N_SERIES = 30
N_TIME = 504

def gen_standardize(x):
    x = np.asarray(x, dtype=float)
    sd = np.std(x)
    return (x - np.mean(x)) / (sd if sd > 1e-12 else 1.0)


def gen_ar1_noise(n, phi, rng):
    eps = rng.normal(size=n)
    out = np.zeros(n, dtype=float)
    for t in range(1, n):
        out[t] = phi * out[t-1] + eps[t]
    return gen_standardize(out)


def gen_make_pattern(kind, n, rng):
    t = np.arange(n, dtype=float)
    phase1, phase2 = rng.uniform(0, 2*np.pi, size=2)
    if kind == "daily":
        z = np.sin(2*np.pi*t/24 + phase1) + 0.25*np.sin(2*np.pi*t/12 + phase2)
    elif kind == "weekly":
        z = np.sin(2*np.pi*t/168 + phase1) + 0.2*np.cos(2*np.pi*t/24 + phase2)
    elif kind == "trend":
        z = np.linspace(-1, 1, n) + 0.25*np.sin(2*np.pi*t/48 + phase1)
    elif kind == "seasonal":
        z = np.sin(2*np.pi*t/48 + phase1) + 0.5*np.cos(2*np.pi*t/96 + phase2)
    else:
        z = gen_ar1_noise(n, 0.6, rng)
    return gen_standardize(z)


def gen_noise_sd_for_target_corr(rho):
    # For two series x1=z+sigma*e1 and x2=z+sigma*e2,
    # with independent standardized noises, Corr(x1,x2)=1/(1+sigma^2).
    if not 0 < rho < 1:
        raise ValueError("rho must be strictly between 0 and 1")
    return np.sqrt(1/rho - 1)


def gen_corr_summary(frame, group_labels, pair_ids=None):
    values = frame.to_numpy(dtype=float)
    corr = np.corrcoef(values)
    n = len(frame)
    within, between, pair_corr = [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            r = corr[i, j]
            if not np.isfinite(r):
                continue
            if group_labels[i] == group_labels[j]:
                within.append(r)
            else:
                between.append(r)
            if (
                pair_ids is not None
                and pair_ids[i] is not None
                and pair_ids[i] == pair_ids[j]
            ):
                pair_corr.append(r)
    within = np.asarray(within)
    between = np.asarray(between)
    pair_corr = np.asarray(pair_corr)

    def distribution_stats(values, prefix):
        if len(values) == 0:
            return {}
        return {
            f"{prefix}_mean": float(np.mean(values)),
            f"{prefix}_median": float(np.median(values)),
            f"{prefix}_p05": float(np.percentile(values, 5)),
            f"{prefix}_p25": float(np.percentile(values, 25)),
            f"{prefix}_p50": float(np.percentile(values, 50)),
            f"{prefix}_p75": float(np.percentile(values, 75)),
            f"{prefix}_p95": float(np.percentile(values, 95)),
            f"{prefix}_min": float(np.min(values)),
            f"{prefix}_max": float(np.max(values)),
        }
    result = {}
    result.update(distribution_stats(within, "within"))
    result.update(
        distribution_stats(np.abs(within), "within_abs")
    )
    result.update(distribution_stats(between, "between"))
    result.update(distribution_stats(pair_corr, "pair"))

    if len(within):
        result.update({
            "within_positive_fraction": float(np.mean(within > 0)),
            "within_negative_fraction": float(np.mean(within < 0)),
            "within_near_zero_fraction": float(
                np.mean(np.abs(within) < 0.10)
            ),
        })
    if len(within):
        result["within_n_pairs"] = len(within)
    return result

GEN_SCENARIOS = {
    "S1_shared_positive": {
        "kind": "positive_groups", "target_corr": 0.85,
        "shared_events": 2, "individual_events": 0, "missing_rate": 0.0,
    },
    "S2_individual_anomalies": {
        "kind": "positive_groups", "target_corr": 0.85,
        "shared_events": 0, "individual_events": 2, "missing_rate": 0.0,
    },
    "S3_negative_pairs": {
        "kind": "negative_pairs", "target_corr": 0.85,
        "shared_events": 1, "individual_events": 0, "missing_rate": 0.0,
    },
    "S4_weak_relationships": {
        "kind": "independent", "target_corr": None,
        "shared_events": 0, "individual_events": 1, "missing_rate": 0.0,
    },
    "S5_heterogeneous_scales": {
        "kind": "positive_groups", "target_corr": 0.85,
        "shared_events": 1, "individual_events": 0, "missing_rate": 0.0,
        "heterogeneous_scales": True,
    },
    "S6_missing_and_sparse": {
        "kind": "positive_groups", "target_corr": 0.85,
        "shared_events": 1, "individual_events": 0, "missing_rate": 0.12,
        "sparse_stretches": True,
    },
    "S7_mixed": {
        "kind": "mixed", "target_corr": 0.85,
        "shared_events": 1, "individual_events": 1, "missing_rate": 0.05,
    },
}

GEN_ANOMALY_TYPES = ["point", "level_shift", "collective", "variance", "seasonal"]


def gen_build_base_signals(scenario, n_series, n_time, rng):
    cfg = GEN_SCENARIOS[scenario]
    kind = cfg["kind"]
    series, group_labels, pair_ids, scales = [], [], [], []
    sigma = gen_noise_sd_for_target_corr(cfg["target_corr"]) if cfg["target_corr"] else None

    if kind == "positive_groups":
        n_groups = 5
        group_size = n_series // n_groups
        latent = [gen_make_pattern(["daily", "weekly", "trend", "seasonal", "ar"][g], n_time, rng)
                  for g in range(n_groups)]
        for i in range(n_series):
            g = min(i // group_size, n_groups-1)
            scale = rng.uniform(0.2, 5.0) if cfg.get("heterogeneous_scales") else rng.uniform(0.8, 1.2)
            noise = gen_ar1_noise(n_time, 0.25, rng)
            x = scale * (latent[g] + sigma * noise)
            series.append(x)
            group_labels.append(f"positive_group_{g}")
            pair_ids.append(None)
            scales.append(scale)

    elif kind == "negative_pairs":
        if n_series % 2:
            raise ValueError("negative-pair scenario requires an even number of series")
        for p in range(n_series // 2):
            z = gen_make_pattern(["daily", "weekly", "trend", "seasonal", "ar"][p % 5], n_time, rng)
            for sign in (1.0, -1.0):
                noise = gen_ar1_noise(n_time, 0.25, rng)
                x = sign * (z + sigma * noise)
                series.append(x)
                group_labels.append(f"anti_pair_{p}")
                pair_ids.append(f"pair_{p}")
                scales.append(1.0)

    elif kind == "independent":
        for i in range(n_series):
            # Each series is generated from an independent stochastic process.
            # No shared deterministic pattern or latent signal is introduced.
            x = gen_ar1_noise(n_time, 0.10, rng)

            series.append(x)
            group_labels.append("weak_independent_collection")
            pair_ids.append(None)
            scales.append(1.0)
            
    elif kind == "mixed":
        # 12 series in three positive groups, 12 in six anti-correlated pairs,
        # and 6 independent series. Each dependence type has explicit labels.
        for g in range(3):
            z = gen_make_pattern(["daily", "weekly", "trend"][g], n_time, rng)
            for _ in range(4):
                x = z + sigma * gen_ar1_noise(n_time, 0.25, rng)
                series.append(x); group_labels.append(f"positive_{g}")
                pair_ids.append(None); scales.append(1.0)
        for p in range(6):
            z = gen_make_pattern(["seasonal", "ar", "daily"][p % 3], n_time, rng)
            for sign in (1.0, -1.0):
                x = sign * (z + sigma * gen_ar1_noise(n_time, 0.25, rng))
                series.append(x); group_labels.append(f"anti_{p}")
                pair_ids.append(f"mixed_pair_{p}"); scales.append(1.0)
        for i in range(6):
            # Independent stochastic processes, without reused deterministic patterns.
            x = gen_ar1_noise(n_time, 0.10, rng)
            series.append(x); group_labels.append(f"weak_{i}")
            pair_ids.append(None); scales.append(1.0)

    return np.asarray(series), group_labels, pair_ids, np.asarray(scales)


def gen_inject_event(x, start, duration, anomaly_type, magnitude, rng):
    x = x.copy()
    effective_duration = 1 if anomaly_type == "point" else duration
    end = min(start + effective_duration, len(x))
    idx = np.arange(start, end)

    if anomaly_type == "point":
        x[start] += magnitude
    elif anomaly_type == "level_shift":
        x[start:end] += magnitude
    elif anomaly_type == "collective":
        x[start:end] += magnitude * np.sin(
            np.linspace(0, 2*np.pi, len(idx), endpoint=False)
        )
    elif anomaly_type == "variance":
        x[start:end] += rng.normal(0, abs(magnitude), size=len(idx))
    elif anomaly_type == "seasonal":
        x[start:end] += magnitude * np.cos(
            2*np.pi*np.arange(len(idx))/max(2, len(idx))
        )
    else:
        raise ValueError(f"Unknown anomaly type: {anomaly_type}")

    return x


def gen_add_anomalies(data, scenario, group_labels, rng):
    cfg = GEN_SCENARIOS[scenario]
    x = data.copy()
    labels = np.zeros(x.shape, dtype=np.uint8)
    records = []
    event_counter = 0

    groups = {}
    for i, group in enumerate(group_labels):
        groups.setdefault(group, []).append(i)

    # Shared events: same time interval and event_id for all series in a group.
    for group, members in groups.items():
        is_shareable_group = (
            group.startswith("positive_")
            or group.startswith("positive_group_")
            or group.startswith("anti_pair_")
            or group.startswith("anti_")
        )
        if cfg["shared_events"] and is_shareable_group:
            for e in range(cfg["shared_events"]):
                start = int(rng.integers(30, x.shape[1] - 30))
                duration = int(rng.integers(4, 8))
                atype = GEN_ANOMALY_TYPES[(event_counter + e) % len(GEN_ANOMALY_TYPES)]
                magnitude = float(rng.choice([-1, 1]) * rng.uniform(3.0, 4.5))
                event_id = f"shared_{event_counter}"
                effective_duration = 1 if atype == "point" else duration
                end = min(start + effective_duration, x.shape[1])

                for i in members:
                    x[i] = gen_inject_event(x[i], start, duration, atype, magnitude, rng)
                    labels[i, start:end] = 1
                    records.append({
                        "event_id": event_id,
                        "series_id": f"ts_{i:02d}",
                        "scope": "shared",
                        "group": group,
                        "start": start,
                        "duration": effective_duration,
                        "type": atype,
                        "magnitude": magnitude,
                    })
                event_counter += 1

    # Individual events: each event belongs to exactly one series.
    if cfg["individual_events"]:
        for i in range(x.shape[0]):
            for e in range(cfg["individual_events"]):
                start = int(rng.integers(30, x.shape[1] - 30))
                duration = int(rng.integers(4, 8))
                atype = GEN_ANOMALY_TYPES[(i + e) % len(GEN_ANOMALY_TYPES)]
                magnitude = float(rng.choice([-1, 1]) * rng.uniform(3.0, 4.5))
                event_id = f"individual_{i}_{e}"
                effective_duration = 1 if atype == "point" else duration
                end = min(start + effective_duration, x.shape[1])

                x[i] = gen_inject_event(x[i], start, duration, atype, magnitude, rng)
                labels[i, start:end] = 1
                records.append({
                    "event_id": event_id,
                    "series_id": f"ts_{i:02d}",
                    "scope": "individual",
                    "group": group_labels[i],
                    "start": start,
                    "duration": effective_duration,
                    "type": atype,
                    "magnitude": magnitude,
                })

    return x, labels, pd.DataFrame(records)


def gen_generate_scenario(scenario, seed=SEED, n_series=N_SERIES, n_time=N_TIME):
    if scenario not in GEN_SCENARIOS:
        raise KeyError(f"Unknown scenario: {scenario}")

    rng = np.random.default_rng(seed)
    base, groups, pair_ids, scales = gen_build_base_signals(
        scenario, n_series, n_time, rng
    )
    series_index = [f"ts_{i:02d}" for i in range(n_series)]
    base_frame = pd.DataFrame(base, index=series_index)
    base_stats = gen_corr_summary(base_frame, groups, pair_ids)

    injected, labels, events = gen_add_anomalies(
        base, scenario, groups, rng
    )
    injected_frame = pd.DataFrame(injected, index=series_index)
    post_anomaly_stats = gen_corr_summary(injected_frame, groups, pair_ids)

    cfg = GEN_SCENARIOS[scenario]
    missing_mask = np.zeros(injected.shape, dtype=bool)

    # Random missingness.
    if cfg["missing_rate"] > 0:
        missing_mask |= rng.random(injected.shape) < cfg["missing_rate"]

    sparse_intervals = []

    # Structured missing and zero stretches. Each interval is sampled once
    # and its exact coordinates are retained in sparse_intervals.
    if cfg.get("sparse_stretches"):
        for i in range(0, n_series, 5):
            interval_type = "missing" if (i // 5) % 2 == 0 else "zero"
            interval_length = 18

            if interval_type == "zero":
                # Do not overwrite an injected anomaly with zeros.
                valid_starts = [
                    start for start in range(50, n_time - 30)
                    if labels[i, start:start + interval_length].sum() == 0
                ]
                if not valid_starts:
                    raise RuntimeError(
                        f"No anomaly-free zero interval available for {series_index[i]}"
                    )
                start = int(rng.choice(valid_starts))
                end = start + interval_length
                injected[i, start:end] = 0.0
                # A zero interval must remain observed, even if random
                # missingness had selected some of its positions.
                missing_mask[i, start:end] = False
            else:
                start = int(rng.integers(50, n_time - 30))
                end = start + interval_length
                missing_mask[i, start:end] = True

            sparse_intervals.append({
                "series_id": series_index[i],
                "start": start,
                "end": end,  # end-exclusive
                "interval_type": interval_type,
            })

    # Apply missingness only after all zero-valued intervals are set.
    frame = pd.DataFrame(injected, index=series_index).mask(missing_mask)
    label_frame = pd.DataFrame(labels, index=series_index)
    observed_labels = label_frame.mask(missing_mask)

    metadata = pd.DataFrame({
        "series_id": series_index,
        "group": groups,
        "pair_id": pair_ids,
        "scale": scales,
        "scenario": scenario,
        "seed": seed,
    })

    return {
        "data": frame,
        "labels": observed_labels,
        "events": events,
        "metadata": metadata,
        "base_stats": base_stats,
        "post_anomaly_stats": post_anomaly_stats,
        "missing_fraction": float(frame.isna().to_numpy().mean()),
        "sparse_intervals": pd.DataFrame(sparse_intervals),
    }



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/synthetic")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n-series", type=int, default=N_SERIES)
    parser.add_argument("--n-time", type=int, default=N_TIME)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "seed": args.seed,
        "n_series": args.n_series,
        "n_time": args.n_time,
        "frequency": "hourly",
        "scenarios": GEN_SCENARIOS,
        "anomaly_types": GEN_ANOMALY_TYPES,
        "notes": [
            "Labels identify injected anomalous points; missing observations are NaN.",
            "Shared events reuse event_id across affected series.",
            "S3 is designed around anti-correlated pairs.",
            "Sparse interval end positions are exclusive."
        ]
    }

    repeatability_rows = []
    for scenario in GEN_SCENARIOS:
        generated = gen_generate_scenario(
            scenario, seed=args.seed, n_series=args.n_series, n_time=args.n_time
        )
        generated["data"].to_csv(output_dir / f"{scenario}_series.csv", index_label="series_id")
        generated["labels"].to_csv(output_dir / f"{scenario}_labels.csv", index_label="series_id")
        generated["events"].to_csv(output_dir / f"{scenario}_events.csv", index=False)
        generated["metadata"].to_csv(output_dir / f"{scenario}_metadata.csv", index=False)
        generated["sparse_intervals"].to_csv(
            output_dir / f"{scenario}_sparse_intervals.csv", index=False
        )
        repeatability_rows.append({
            "scenario": scenario,
            "missing_fraction": generated["missing_fraction"],
            "n_events": len(generated["events"]),
            "within_corr_mean": generated["base_stats"].get("within_mean", np.nan),
            "between_corr_mean": generated["base_stats"].get("between_mean", np.nan)
        })

    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    pd.DataFrame(repeatability_rows).to_csv(
        output_dir / "generation_summary.csv", index=False
    )
    print(f"Generated {len(GEN_SCENARIOS)} scenarios in {output_dir.resolve()}")


if __name__ == "__main__":
    main()
