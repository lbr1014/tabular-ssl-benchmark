"""Verify same-budget supervised TabPFN comparisons."""

import pandas as pd
import pytest

from analysis.comparisons import add_tabpfn_reference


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
