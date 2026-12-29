# Experimental specification — Pairwise Aggregation v1.1

## 1. Analysis unit and input

The method operates on a collection of category-defined univariate time series
\(\mathcal{T}=\{T_1,\ldots,T_N\}\). The input is a DataFrame with timestamps
as rows and original series as columns. The time index must be unique and
sorted.

## 2. Preprocessing

Each original series is Z-score standardized once using its observed values:

\[
z_{i,t}=\frac{x_{i,t}-\mu_i}{\sigma_i}.
\]

Missing values are retained; no zero imputation is performed. Aggregated
profiles are not re-standardized. Pointwise aggregation uses strict missing
value propagation: an aggregate is missing wherever any constituent profile
is missing.

## 3. Similarity and candidate selection

Similarity is signed Pearson correlation calculated using pairwise-complete
observations. A pair is eligible when

\[
r_{ij}\geq\tau_{corr},\qquad \tau_{corr}=0.80.
\]

Absolute correlation is not used in the main method. Candidate pairs are
ordered by decreasing correlation, with deterministic identifier-based
tie-breaking. At least three pairwise-complete observations are required.

## 4. Aggregation

For clusters \(C_a\) and \(C_b\), the main aggregation operator is the
pointwise sum of their already standardized profiles:

\[
Z_{C_a\cup C_b}(t)=Z_{C_a}(t)+Z_{C_b}(t).
\]

No re-standardization is applied after merging.

## 5. Operational anomaly-preservation criterion

The Matrix Profile detector is applied to each original series. Let
\(A_i=D(Z_i)\) be the detected event timestamps for original series \(i\).
For a proposed merge, the operational reference is the union of the original
member event sets:

\[
A^{ref}_{C_a\cup C_b}=\bigcup_{i\in C_a\cup C_b} A_i.
\]

The detector is applied to the candidate aggregate, producing
\(A^{det}_{C_a\cup C_b}\). Precision, recall and F1 are computed using exact
timestamp matching in the main configuration. A merge is accepted if

\[
F1(A^{ref}_{C_a\cup C_b},A^{det}_{C_a\cup C_b})\geq 0.90.
\]

If both sets are empty, F1 is defined as 1; if exactly one is empty, F1 is 0.
Detector-derived reference events are operational pseudo-labels, not
independent ground truth. Injected anomaly labels are used separately for
external evaluation.

## 6. Cluster-size calibrated Matrix Profile detector

The main synthetic configuration uses STUMPY Matrix Profile with window
length 5, `normalize=False`, and event mapping `start`. A fixed Q95 threshold
is selected according to the number of original series represented by a
profile:

| Cluster size | Q95 threshold |
|---:|---:|
| 1 | 2.01264 |
| 2 | 2.98837 |
| 3 | 3.79907 |
| 4 | 4.52194 |
| 5 | 5.14982 |
| 6 | 5.81645 |
| 7 | 6.34213 |
| 8 | 6.87036 |

These thresholds were obtained from 2,000 synthetic calibration replicates
under a positive-correlation reference setting of rho=0.85. They are
configuration-specific and must not be interpreted as universal. Experiments
using this map enforce a maximum cluster size of 8. Calibration and test
seeds must be kept separate.

## 7. Greedy bottom-up algorithm

1. Initialize each original series as a singleton cluster and detect its events.
2. Compute signed Pearson correlations between active cluster profiles.
3. Retain pairs with correlation at least 0.80 and order them deterministically.
4. For each candidate, skip it if the combined membership size would exceed 8
   (when the maximum-size constraint is enabled).
5. Sum the candidate profiles and detect events using the threshold associated
   with the proposed cluster size.
6. Compare detected events with the union of original-member event sets.
7. Accept the merge if F1 is at least 0.90.
8. After an accepted merge, replace the parent clusters and recompute all
   active pairwise similarities.
9. Rejected pairs are not revisited within the same active state. Stop when no
   eligible candidate can be accepted.

This is a greedy procedure; it does not claim a global optimum.

## 8. External evaluation and baselines

Injected anomaly labels are used only for external evaluation, independently
of the detector-derived operational criterion. For the multi-seed comparison,
hierarchical average-linkage and random aggregation are evaluated at the same
target number of clusters returned by Pairwise Aggregation, with a maximum
cluster size of 8. Random aggregation is repeated 20 times within each data
seed; the 20 results are averaged within seed before seed-level inference.

The multi-seed validation described in the reference notebook covers S1 and
S5, with 30 independent data-generation seeds per scenario. The seven-scenario
synthetic suite and this two-scenario multi-seed validation should be reported
as distinct experimental components.

## 9. Per-run reproducibility

Each run should retain:
- exact JSON configuration;
- scenario and data-generation seed;
- calibration map and calibration provenance;
- Python and package versions;
- input-data identifier/hash;
- merge history and final cluster membership;
- external evaluation metrics.

Use `reproducibility.save_run_configuration` to save a JSON snapshot of the
configuration and software environment alongside run outputs.

## 10. Terminology and limitations

Describe the input as a collection of category-defined univariate time series,
not as a conventional multivariate time series unless the representation
actually has multiple variables per observation. Describe detector-derived
events as pseudo-labels / operational references. Avoid claims that the method
always improves external F1: its effect can depend on the scenario and
aggregation structure.
