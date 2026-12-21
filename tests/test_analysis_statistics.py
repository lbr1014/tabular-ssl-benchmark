"""Tests for paired dataset-level bootstrap intervals."""

import numpy as np
import pandas as pd
import pytest

from analysis.statistics import friedman_test, paired_bootstrap_ci


def test_friedman_ties_and_permutation_probability():
    # With one tied pair in each block, the two winners coincide with probability 1/3.
    scores = pd.DataFrame([[3, 1, 1], [4, 2, 2]])
    report = friedman_test(scores)
    assert report["statistic"] == pytest.approx(4)
    assert report["p_value"] == pytest.approx(1 / 3, abs=0.01)
    assert report == friedman_test(scores.iloc[::-1, ::-1])
    balanced = pd.DataFrame([[1, 2, 3], [3, 2, 1]])
    assert friedman_test(balanced)["p_value"] == 1


def test_friedman_unavailable_or_incomplete_blocks():
    scores = pd.DataFrame([[1, 1, 1], [2, 2, 2]])
    assert friedman_test(scores)["status"] == "all_tied"
    assert friedman_test(scores.iloc[:, :2])["status"] == "insufficient_data"
    with pytest.raises(ValueError, match="complete"):
        friedman_test(scores.replace(2, np.nan))
    with pytest.raises(ValueError, match="unique"):
        friedman_test(pd.concat([scores, scores]))


def test_bootstrap_resamples_paired_differences():
    delta = pd.Series([-0.2, 0.1, 0.3, 0.05, 0.02], index=list("abcde"))
    rng = np.random.default_rng(42)
    samples = rng.choice(delta.to_numpy(), size=(10_000, len(delta)), replace=True)
    expected = np.percentile(samples.mean(axis=1), [2.5, 97.5])
    assert paired_bootstrap_ci(delta) == pytest.approx(expected)
    assert paired_bootstrap_ci(delta.iloc[::-1]) == pytest.approx(expected)
    assert paired_bootstrap_ci(-delta) == pytest.approx(-expected[::-1])


def test_bootstrap_requires_multiple_independent_datasets():
    assert np.isnan(paired_bootstrap_ci(pd.Series(dtype=float))).all()
    assert np.isnan(paired_bootstrap_ci(pd.Series([0.1]))).all()
    assert paired_bootstrap_ci(pd.Series([0.2, 0.2])) == pytest.approx((0.2, 0.2))
    with pytest.raises(ValueError, match="per dataset"):
        paired_bootstrap_ci(pd.Series([0.1, 0.2], index=["a", "a"]))
    with pytest.raises(ValueError, match="finite"):
        paired_bootstrap_ci(pd.Series([0.1, np.inf]))
