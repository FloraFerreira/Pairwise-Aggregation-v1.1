import numpy as np
import pandas as pd

from similarity import (
    compute_similarity,
    select_candidate_pairs,
    get_candidate_pairs,
)


def test_similarity_module_behaviour():
    # Controlled data: positive pair, negative pair, weakly related series,
    # and a constant series.
    rng = np.random.default_rng(123)
    n = 300
    latent = rng.normal(size=n)

    df = pd.DataFrame(
        {
            "A": latent + rng.normal(scale=0.05, size=n),
            "B": latent + rng.normal(scale=0.05, size=n),
            "C": -latent + rng.normal(scale=0.05, size=n),
            "D": rng.normal(size=n),
            "E_constant": np.ones(n),
        }
    )

    # Introduce missing values to check pairwise-complete counts.
    df.loc[0:9, "B"] = np.nan

    # Correlation calculation
    sim = compute_similarity(df, min_periods=20)
    R = sim.correlations
    N = sim.n_observations

    assert R.loc["A", "B"] > 0.95
    assert R.loc["A", "C"] < -0.95
    assert np.isnan(R.loc["A", "E_constant"])
    assert N.loc["A", "B"] == 290

    # Candidate selection: signed threshold means A-B is selected, A-C is not.
    selected = select_candidate_pairs(sim, correlation_threshold=0.90)
    pairs = selected.pairs

    assert len(pairs) == 1
    assert pairs.iloc[0]["series_i"] == "A"
    assert pairs.iloc[0]["series_j"] == "B"
    assert pairs.iloc[0]["correlation"] >= 0.90

    # Convenience function
    sim2, candidates2 = get_candidate_pairs(
        df,
        correlation_threshold=0.90,
        min_periods=20,
    )
    pd.testing.assert_frame_equal(sim.correlations, sim2.correlations)
    pd.testing.assert_frame_equal(pairs, candidates2.pairs)

    # Threshold validation
    try:
        select_candidate_pairs(sim, correlation_threshold=1.5)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid threshold should raise ValueError.")

    print("All similarity tests passed.")
    print("\\nPearson correlation matrix:")
    print(R.round(3))
    print("\\nCandidate pairs at threshold 0.90:")
    print(pairs)
