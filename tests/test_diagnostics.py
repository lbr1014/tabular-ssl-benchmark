"""Regression tests for inactive training, small differences and small samples."""

import numpy as np
import pandas as pd
import pytest

from analysis.diagnostics import self_training_report
from analysis.figures import calibration_figure, comparison_figure, coverage_figure
from analysis.statistics import wilcoxon_feasibility
from ssl_methods.self_training import SelfTrainingMethod


@pytest.mark.parametrize("n, limit, expected, reason", [
    (0, 3, [], "no_unlabeled"),
    (1, 3, [0], "below_threshold"),
    (2, 1, [1], "max_iterations"),
    (2, 3, [1, 1], "all_labeled"),
])
def test_training_trace(n, limit, expected, reason):
    class Model:
        classes_ = np.array([0, 1])

        def fit(self, x, y):
            return self

        def predict_proba(self, x):
            proba = np.full((len(x), 2), 0.5)
            if n == 2:
                proba[0] = [0.95, 0.05]
            return proba

    _, covered, trace = SelfTrainingMethod(max_iterations=limit).fit_with_diagnostics(
        model=Model(), x_labeled=np.eye(2), y_labeled=np.array([0, 1]),
        x_unlabeled=np.ones((n, 2)),
    )
    assert trace == {"accepted": expected, "stop_reason": reason}
    assert covered == sum(expected)


def test_legacy_training_summary_keeps_unrecorded_iterations_unknown():
    rows = pd.DataFrame({
        "n_unlabeled": [10, 9, 0], "n_unlabeled_covered": [0, 5, 0],
        "label_fraction": [0.1, 0.1, 1.0],
    }).assign(ssl_method="self_training", strategy="self_training / m",
              dataset_name="d", test_size=0.2)
    report = self_training_report(rows)
    assert report.inactive_pct.tolist() == [50]
    assert report.mean_updates.isna().all()
    assert report.coverage.iloc[0] == pytest.approx(5 / 19)


def test_holm_resolution_depends_on_datasets_and_family_size():
    pairs = pd.DataFrame({"label_fraction": [0.1] * 21 + [1.0] * 6, "datasets": 7})
    report = wilcoxon_feasibility(pairs)
    assert report.comparisons.tolist() == [21, 6, 27]
    assert report.min_exact_p.eq(2 / 128).all()
    assert not report.rejection_possible.any()
    assert wilcoxon_feasibility(pairs.assign(datasets=15)).rejection_possible.all()
    assert wilcoxon_feasibility(pairs.assign(datasets=1)).rejection_possible.isna().all()


def test_close_scores_show_a_nonzero_gap_and_new_figures_use_distinct_metrics():
    summary = pd.DataFrame({
        "strategy": ["self_training / tabpfn_v2", "supervised / tabpfn_v2"],
        "mean_f1_macro": [0.760933792, 0.760907227], "mean_f1_rank": [3.4, 3.4],
        "mean_total_time_s": [2.2, 0.3], "mean_ssl_coverage": [0.45, np.nan],
        "mean_ece": [0.08, 0.06], "mean_nll": [0.42, 0.38],
        "mean_brier_score": [0.25, 0.24], "label_fraction": [0.2, 0.2],
    })
    ax = comparison_figure(summary.set_index("strategy"), 0.2, 0.2).axes[0]
    assert {"<0.01", "0.76093", "0.76091"} <= {t.get_text() for t in ax.texts}
    assert coverage_figure(summary).axes[0].lines[0].get_ydata()[0] == 45
    axes = calibration_figure(summary).axes
    assert [ax.lines[0].get_ydata()[0] for ax in axes] == [0.06, 0.38, 0.24]
