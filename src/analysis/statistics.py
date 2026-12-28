"""Inference across datasets after averaging repeated splits."""

from itertools import combinations
from math import erfc, sqrt

import numpy as np
import pandas as pd

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 42
FRIEDMAN_PERMUTATIONS = 50_000
FRIEDMAN_SEED = 42
TIE_TOLERANCE = 1e-10
ALPHA = 0.05


def wilcoxon_test(delta: pd.Series) -> dict:
    """Two-sided signed-rank test on independent, symmetric dataset differences.

    Drop numerical zeros (Wilcox convention). Positive rank-biserial
    correlation favors the strategy over the reference.
    """
    values = delta.to_numpy(dtype=float)
    if not delta.index.is_unique or not np.isfinite(values).all():
        raise ValueError("Expected one finite difference per dataset.")
    nonzero = values[np.abs(values) > TIE_TOLERANCE]
    n = len(nonzero)
    # Double midranks so tied absolute differences have integer weights.
    ranks = (2 * pd.Series(np.abs(nonzero).round(10)).rank(method="average")).astype(
        int
    )
    pos = int(ranks[nonzero > 0].sum())
    neg = int(ranks[nonzero < 0].sum())
    tail = min(pos, neg)
    report = {
        "datasets": len(values),
        "nonzero": n,
        "zeros": len(values) - n,
        "w_plus": pos / 2,
        "w_minus": neg / 2,
        "statistic": tail / 2,
        "rank_biserial": (pos - neg) / (pos + neg) if n else np.nan,
        "method": "none",
    }
    if len(values) < 2:
        return {**report, "status": "insufficient_data", "p_value": np.nan}
    if not n:
        return {**report, "status": "all_tied", "p_value": 1.0}
    if n <= 100:
        # Count sign assignments in the smaller tail, including its endpoint.
        counts = [1] + [0] * tail
        for weight in ranks.tolist():
            for j in range(tail, weight - 1, -1):
                counts[j] += counts[j - weight]
        p = min(1.0, 2 * sum(counts) / (1 << n))
        method = "exact"
    else:
        # Under random signs, variance of the signed sum is sum(rank**2).
        p = erfc(abs(pos - neg) / sqrt(2 * float(ranks.pow(2).sum())))
        method = "normal"
    return {**report, "status": "ok", "method": method, "p_value": p}


def add_holm(report: pd.DataFrame, suffix: str = "") -> pd.DataFrame:
    """Adjust a single planned family, retaining untestable rows in its size."""
    out = report.copy()
    p = out["p_value"].astype(float)
    if not p.dropna().between(0, 1).all():
        raise ValueError("Invalid p-value.")
    ordered = p.fillna(1.0).sort_values()
    adjusted = (ordered * np.arange(len(p), 0, -1)).cummax().clip(upper=1)
    adjusted = adjusted.reindex(p.index).where(p.notna())
    out["holm_family_size" + suffix] = len(p)
    out["p_holm" + suffix] = adjusted
    out["reject_holm" + suffix] = adjusted.le(ALPHA).astype("boolean").where(p.notna())
    return out


def wilcoxon_pairs(scores: pd.DataFrame) -> pd.DataFrame:
    """One hypothesis per unordered pair at a fixed budget, TabPFN last."""
    if (
        not scores.columns.is_unique
        or not np.isfinite(scores.to_numpy(dtype=float)).all()
    ):
        raise ValueError("Expected complete scores for distinct strategies.")
    strategies = sorted(scores, key=lambda s: (s == "supervised / tabpfn_v2", s))
    rows = [
        {"strategy": a, "reference": b, **wilcoxon_test(scores[a] - scores[b])}
        for a, b in combinations(strategies, 2)
    ]
    columns = [
        "strategy",
        "reference",
        "datasets",
        "nonzero",
        "zeros",
        "w_plus",
        "w_minus",
        "statistic",
        "rank_biserial",
        "method",
        "status",
        "p_value",
    ]
    return add_holm(pd.DataFrame(rows, columns=columns))


def wilcoxon_feasibility(pairs: pd.DataFrame) -> pd.DataFrame:
    """Best possible first Holm rejection with exact two-sided signed ranks.

    The most favorable case has no zeros and all signs agree. This bound
    concerns the whole family, not the adjusted p-value of an individual pair.
    """
    rows = []
    if pairs.empty:
        return pd.DataFrame()
    families = [*pairs.groupby("label_fraction"), (None, pairs)]
    for fraction, family in families:
        n = int(family.datasets.max())
        m = len(family)
        exact = 2 <= n <= 100
        threshold = ALPHA / m
        minimum = 2.0 ** (1 - n) if exact else np.nan
        rows.append(dict(
            family="all" if fraction is None else "budget",
            label_fraction=fraction, datasets=n, comparisons=m, alpha=ALPHA,
            first_holm_threshold=threshold, min_exact_p=minimum,
            rejection_possible=minimum <= threshold if exact else None,
        ))
    return pd.DataFrame(rows)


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
