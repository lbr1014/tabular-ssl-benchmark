"""Inference across datasets after averaging repeated splits."""

import numpy as np
import pandas as pd

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 42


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
