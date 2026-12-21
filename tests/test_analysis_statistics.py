"""Tests for paired dataset-level bootstrap intervals."""

import numpy as np
import pandas as pd
import pytest

from analysis.statistics import paired_bootstrap_ci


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
