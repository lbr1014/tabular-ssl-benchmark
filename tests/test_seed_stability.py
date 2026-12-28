"""Seed diagnostics use the same test split for both classifiers."""

import numpy as np
import pandas as pd
import pytest

from analysis.seed_stability import seed_reports


def test_seed_means_ranks_and_paired_leave_one_out():
    # Opposite shifts between datasets cancel for the supervised classifier.
    scores = pd.DataFrame(
        {"base": [0.2, 0.6, 0.4, 0.8, 0.4, 0.6], "st": [0.3, 0.5, 0.4, 0.9, 0.3, 0.6]},
        index=pd.MultiIndex.from_product(
            [["a", "b"], [2, 7, 42]], names=["dataset_name", "seed"]
        ),
    )
    group = (
        scores.reset_index()
        .melt(
            id_vars=["dataset_name", "seed"], var_name="strategy", value_name="f1_macro"
        )
        .assign(test_size=0.2, label_fraction=0.1)
    )
    deltas = (scores.st - scores.base).to_frame("st")
    details, summary = seed_reports(group.iloc[::-1], pd.Index(["st", "base"]), deltas)
    st = details[details.strategy.eq("st")].set_index("seed")
    assert st.mean_dataset_rank.tolist() == [1, 2, 1.5]
    assert st.mean_f1_macro.tolist() == pytest.approx([0.6, 0.4, 0.5])
    assert st.loc[7, "mean_ssl_gain_without_seed"] == pytest.approx(0.05)
    assert st.loc[2, "mean_f1_macro_without_seed"] == pytest.approx(0.45)
    summary = summary.set_index("strategy")
    assert summary.loc["st", "std_f1_across_seeds"] == pytest.approx(0.1)
    assert summary.loc["st", "seeds_improved_pct"] == pytest.approx(100 / 3)
    assert summary.loc["st", "std_rank_across_seeds"] == pytest.approx(0.5)
    assert summary.loc["base", "std_f1_across_seeds"] == pytest.approx(0)
    assert summary.loc["base", "mean_within_dataset_f1_std"] == pytest.approx(0.2)
    assert np.isnan(summary.loc["base", "seeds_improved_pct"])
