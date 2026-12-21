"""Verify same-budget supervised TabPFN comparisons."""

import pandas as pd
import pytest

from analysis.comparisons import add_tabpfn_reference, pairwise_f1


def test_pairwise_f1_counts_shared_datasets_in_both_directions():
    scores = pd.DataFrame(
        {
            "A": [0.8, 0.6, 0.4, 0.7, 0.9],
            "B": [0.7, 0.5, 0.4 + 1e-11, 0.8, None],
        }
    )
    pairs = pairwise_f1(scores).set_index(["strategy", "reference"])
    assert len(pairs) == 2
    counts = ["datasets", "wins", "ties", "losses"]
    assert pairs.loc[("A", "B"), counts].tolist() == [4, 2, 1, 1]
    assert pairs.loc[("B", "A"), counts].tolist() == [4, 1, 1, 2]
    assert pairs.loc[("A", "B"), "mean_f1_delta"] == pytest.approx(0.025)
    assert pairs.loc[("A", "B"), "mean_f1_delta_ci95_low"] == pytest.approx(
        -pairs.loc[("B", "A"), "mean_f1_delta_ci95_high"]
    )
    assert pairwise_f1(scores[["A"]]).empty


def test_tabpfn_pairs_only_matching_supervised_scores():
    rows = pd.DataFrame(
        [
            ("supervised", "tabpfn_v2", 0.7),
            ("self_training", "tabpfn_v2", 0.8),
            ("label_spreading", None, 0.5),
            ("supervised", "random_forest", 0.6),
        ],
        columns=["ssl_method", "model_name", "f1_macro"],
    ).assign(dataset_name="a", label_fraction=0.1, seed=1, test_size=0.2)
    baseline = rows.iloc[:1].assign(f1_macro=0.9)
    data = pd.concat(
        [
            rows,
            baseline.assign(dataset_name="b"),
            baseline.assign(seed=2),
            baseline.assign(label_fraction=1.0),
            baseline.assign(test_size=0.3),
        ]
    )
    paired = add_tabpfn_reference(data)
    assert paired["f1_delta_vs_tabpfn"].tolist() == pytest.approx(
        [0, 0.1, -0.2, -0.1, 0, 0, 0, 0]
    )
    assert add_tabpfn_reference(rows.iloc[1:])["f1_delta_vs_tabpfn"].isna().all()
    with pytest.raises(pd.errors.MergeError):
        add_tabpfn_reference(pd.concat([rows, baseline]))
