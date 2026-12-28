"""Check the quantities plotted in the scientific reports."""

import pandas as pd
import pytest

from analysis.figures import (
    comparison_figure,
    tabpfn_figure,
    paired_f1_figure,
    retention_figure,
    savings_figure,
    seed_stability_figure,
)
from analysis.statistics import paired_bootstrap_ci


def test_seed_plot_orders_seeds_and_shows_gains_in_percentage_points():
    rows = pd.DataFrame(
        {
            "seed": [42, 2, 42, 2],
            "label_fraction": [0.2, 0.2, 0.1, 0.1],
            "mean_ssl_gain": [0.02, -0.02, 0.01, 0.03],
        }
    ).assign(strategy="self_training / tabpfn_v2")
    ax = seed_stability_figure(rows).axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["Seed 2", "Seed 42", "Mean"]
    assert [t.get_text() for t in ax.texts] == [
        "+3.00",
        "-2.00",
        "+1.00",
        "+2.00",
        "+2.00",
        "0.00",
    ]
    assert seed_stability_figure(rows[rows.seed.eq(2)]) is None
    assert seed_stability_figure(rows.assign(mean_ssl_gain=float("nan"))) is None


def test_retention_figure_keeps_above_baseline_and_skips_missing_reference():
    rows = pd.DataFrame(
        {
            "strategy": ["label_spreading"] * 2,
            "label_fraction": [0.5, 0.1],
            "mean_retention_pct": [102.5, 85.0],
            "mean_retention_vs_tabpfn_pct": [float("nan")] * 2,
        }
    )
    fig = retention_figure(rows)
    assert len(fig.axes) == 1
    assert [t.get_text() for t in fig.axes[0].texts] == ["85.0%", "102.5%"]
    assert retention_figure(rows.assign(mean_retention_pct=float("nan"))) is None


def test_savings_figure_distinguishes_zero_from_unreached():
    rows = pd.DataFrame(
        {
            "target_pct": [90, 95, 99],
            "datasets_reached": [3, 1, 0],
            "mean_savings_pct_reached": [60, 0, float("nan")],
        }
    ).assign(reference="own", strategy="label_spreading", datasets_with_reference=4)
    fig = savings_figure(rows, "own")
    assert [[t.get_text() for t in ax.texts] for ax in fig.axes] == [
        ["60.0%", "3/4"],
        ["0.0%", "1/4"],
        ["—", "0/4"],
    ]
    assert fig.axes[0].patches[-1].get_width() == 60
    assert savings_figure(rows, "tabpfn_v2") is None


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
