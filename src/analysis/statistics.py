"""Inference across datasets after averaging repeated splits."""

import numpy as np
import pandas as pd

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 42
FRIEDMAN_PERMUTATIONS = 50_000
FRIEDMAN_SEED = 42


def friedman_test(scores: pd.DataFrame) -> dict[str, int | float | str]:
    """Test exchangeability of strategies within complete dataset blocks."""
    n, k = scores.shape
    if not scores.index.is_unique or not scores.columns.is_unique:
        raise ValueError("Expected unique datasets and strategies.")
    if not np.isfinite(scores.to_numpy(dtype=float)).all():
        raise ValueError("Friedman requires complete dataset blocks.")
    report = {
        "datasets": n,
        "strategies": k,
        "statistic": np.nan,
        "p_value": np.nan,
        "permutations": 0,
        "seed": FRIEDMAN_SEED,
    }
    if n < 2 or k < 3:
        return {**report, "status": "insufficient_data"}

    ordered = scores.sort_index().sort_index(axis=1)
    ranks = ordered.rank(axis=1, method="average", ascending=False).to_numpy()
    centered = ranks - (k + 1) / 2
    # Within-block rank variation accounts for ties and is permutation invariant.
    variation = np.square(centered).sum()
    if variation == 0:
        return {**report, "status": "all_tied"}
    observed = np.square(centered.sum(axis=0)).sum()
    rng = np.random.default_rng(FRIEDMAN_SEED)
    extreme = 0
    for start in range(0, FRIEDMAN_PERMUTATIONS, 512):
        size = min(512, FRIEDMAN_PERMUTATIONS - start)
        shuffled = rng.permuted(np.broadcast_to(centered, (size, n, k)), axis=2)
        simulated = np.square(shuffled.sum(axis=1)).sum(axis=1)
        extreme += int(np.count_nonzero(simulated >= observed))
    return {
        **report,
        "status": "ok",
        "statistic": float((k - 1) * observed / variation),
        "p_value": (extreme + 1) / (FRIEDMAN_PERMUTATIONS + 1),
        "permutations": FRIEDMAN_PERMUTATIONS,
    }


def paired_bootstrap_ci(delta: pd.Series) -> tuple[float, float]:
    """Return a pointwise 95% percentile interval for the mean paired difference.

    Each index identifies one dataset. Sorting and restarting the local RNG
    gives the same resampled datasets for both directions of a comparison.
    """
    if not delta.index.is_unique:
        raise ValueError("Expected one paired difference per dataset.")
    values = delta.sort_index().to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Paired differences must be finite.")
    if values.size < 2:
        return np.nan, np.nan

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = np.empty(BOOTSTRAP_RESAMPLES)
    for start in range(0, len(means), 512):
        batch = means[start : start + 512]
        batch[:] = rng.choice(values, size=(len(batch), len(values))).mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    return float(lower), float(upper)
