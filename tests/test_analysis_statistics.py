"""Tests for dataset-level statistical inference."""

import numpy as np
import pandas as pd
import pytest

from analysis.statistics import (
    add_holm,
    friedman_test,
    paired_bootstrap_ci,
    wilcoxon_pairs,
    wilcoxon_test,
)


def test_signed_ranks_ties_zeros_and_direction():
    delta = pd.Series([0, 1e-11, -0.1, 0.1, 0.2, 0.3])
    result = wilcoxon_test(delta)
    assert result["nonzero"] == 4 and result["zeros"] == 2
    assert result["w_plus"] == 8.5
    assert result["statistic"] == result["w_minus"] == 1.5
    assert result["rank_biserial"] == pytest.approx(0.7)
    assert result["p_value"] == 6 / 16
    reverse = wilcoxon_test(-delta)
    assert reverse["rank_biserial"] == pytest.approx(-0.7)
    assert reverse["p_value"] == result["p_value"]


def test_signed_ranks_edge_cases():
    assert wilcoxon_test(pd.Series([1] * 7))["p_value"] == 2 / 128
    assert wilcoxon_test(pd.Series([0, 1]))["p_value"] == 1
    tied = wilcoxon_test(pd.Series([0, 0]))
    assert tied["status"] == "all_tied" and tied["p_value"] == 1
    assert np.isnan(tied["rank_biserial"])
    assert np.isnan(wilcoxon_test(pd.Series([1]))["p_value"])
    assert wilcoxon_test(pd.Series([1, -1] * 51))["p_value"] == 1
    with pytest.raises(ValueError, match="finite"):
        wilcoxon_test(pd.Series([1, np.inf]))
    with pytest.raises(ValueError, match="finite"):
        wilcoxon_test(pd.Series([1, 2], index=["a", "a"]))


def test_holm_preserves_order_and_missing_decisions():
    report = add_holm(pd.DataFrame({"p_value": [0.03, 0.01, 0.035, np.nan, 0.9]}))
    np.testing.assert_allclose(report.p_holm, [0.12, 0.05, 0.12, np.nan, 1])
    assert report.reject_holm.dropna().tolist() == [False, True, False, False]
    assert pd.isna(report.reject_holm.iloc[3])
    with pytest.raises(ValueError):
        add_holm(pd.DataFrame({"p_value": [-1]}))


def test_holm_family_has_no_reverse_pairs():
    ref = "supervised / tabpfn_v2"
    scores = pd.DataFrame({ref: [0.5] * 7, "b": [0.7] * 7, "a": [0.8] * 7})
    pairs = wilcoxon_pairs(scores)
    assert list(zip(pairs.strategy, pairs.reference)) == [
        ("a", "b"),
        ("a", ref),
        ("b", ref),
    ]
    assert pairs.holm_family_size.eq(3).all()
    assert pairs.p_holm.eq(3 * 2 / 128).all()
    assert wilcoxon_pairs(scores[[ref]]).empty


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
