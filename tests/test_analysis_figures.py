"""Check the quantities plotted in the scientific reports."""

import pandas as pd
import pytest

from analysis.figures import comparison_figure, tabpfn_figure, paired_f1_figure
from analysis.statistics import paired_bootstrap_ci


def test_comparison_orders_by_f1_and_marks_ties_and_fastest_time():
    summary = pd.DataFrame(
        {
            "mean_f1_macro": [0.71, 0.735],
            "mean_f1_rank": [1.5, 1.5],
            "mean_total_time_s": [0.003, 0.2],
            "execution_device": ["cpu", "cuda:0"],
        },
        index=["supervised / random_forest", "supervised / tabpfn_v2"],
    )
    ax = comparison_figure(summary, 0.1, 0.2).axes[0]
    labels = {t.get_text(): t for t in ax.texts}
    assert labels["TabPFN v2"].get_position()[1] == 0
    assert labels["2.50"].get_position()[1] == 1
    assert labels["3.0 ms"].get_weight() == "bold"
    assert (
        sum(t.get_text() == "1.50" and t.get_weight() == "bold" for t in ax.texts) == 2
    )


def test_tabpfn_plot_uses_exported_bounds_in_percentage_points():
    pairs = pd.DataFrame(
        [
            dict(
                strategy="label_spreading",
                reference="supervised / tabpfn_v2",
                mean_f1_delta=-0.02,
                mean_f1_delta_ci95_low=-0.05,
                mean_f1_delta_ci95_high=0.01,
                label_fraction=0.1,
            )
        ]
    )
    ax = tabpfn_figure(pairs, 0.2).axes[0]
    assert ax.collections[0].get_segments()[0][:, 0] == pytest.approx([-5, 1])
    assert ax.collections[1].get_offsets()[0, 0] == pytest.approx(-2)
    assert tabpfn_figure(pairs.assign(reference="other"), 0.2) is None


def test_paired_figure_uses_bootstrap_for_dataset_mean():
    delta = pd.Series([0.05, 0.01, -0.02, 0.01], name="self_training / tabpfn_v2")
    ax = paired_f1_figure(delta.to_frame(), 0.1, 0.2).axes[0]
    bounds = ax.collections[1].get_segments()[0][:, 0]
    assert bounds == pytest.approx([100 * v for v in paired_bootstrap_ci(delta)])
    assert ax.collections[2].get_offsets()[0, 0] == pytest.approx(100 * delta.mean())
