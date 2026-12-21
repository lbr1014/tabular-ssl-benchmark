"""Check dataset-level ratios and missing fully labeled references."""

import pandas as pd
import pytest

from analysis.label_efficiency import retention_reports, threshold_reports


def test_retention_averages_ratios_and_keeps_scores_above_reference():
    tabpfn = "supervised / tabpfn_v2"
    graph = "label_spreading"
    data = pd.DataFrame(
        [
            ("a", 0.2, graph, 0.1, 0.6, 0.5),
            ("b", 0.2, graph, 0.1, 0.4, 0.8),
            ("a", 0.2, tabpfn, 1.0, 0.75, 0.75),
            ("b", 0.2, tabpfn, 1.0, 0.5, 0.5),
            ("a", 0.3, graph, 0.1, 0.3, 0.0),
        ],
        columns=[
            "dataset_name",
            "test_size",
            "strategy",
            "label_fraction",
            "f1_macro",
            "full_label_f1",
        ],
    )
    data["full_label_reference"] = data.strategy
    data["n_train"] = 100
    data["n_labeled"] = data.label_fraction * 100
    details, summary = retention_reports(data)
    assert details.retention_pct.iloc[:2].tolist() == pytest.approx([120, 50])
    assert pd.isna(details.retention_pct.iloc[-1])
    assert pd.isna(details.retention_vs_tabpfn_pct.iloc[-1])
    row = summary[(summary.test_size == 0.2) & (summary.strategy == graph)].iloc[0]
    assert row.mean_retention_pct == pytest.approx(85)
    assert row.mean_retention_vs_tabpfn_pct == pytest.approx(80)
    assert row.datasets_with_reference == row.datasets_with_tabpfn == 2


def test_thresholds_use_first_observed_hit_and_actual_label_counts():
    curve = pd.DataFrame(
        {
            "label_fraction": [1.0, 0.5, 0.2],
            "n_labeled": [13, 6, 2],
            "retention_pct": [100, 89, 95],
            "retention_vs_tabpfn_pct": [94, 90, 86],
        }
    ).assign(dataset_name="a", test_size=0.2, strategy="model", n_train=13)
    other = curve.assign(dataset_name="b", retention_vs_tabpfn_pct=80)
    data, summary = threshold_reports(pd.concat([curve, other]))
    rows = data[data.dataset_name.eq("a")].set_index(["reference", "target_pct"])
    hit = rows.loc[("own", 95)]
    assert hit.min_label_fraction == 0.2
    assert hit.labels_needed == 2 and hit.labels_saved == 11
    assert hit.savings_pct == pytest.approx(100 * 11 / 13)
    assert rows.loc[("own", 99), "savings_pct"] == 0
    assert rows.loc[("tabpfn_v2", 95), "status"] == "not_reached"
    assert pd.isna(rows.loc[("tabpfn_v2", 95), "labels_needed"])
    common = summary[summary.reference.eq("tabpfn_v2")].set_index("target_pct")
    assert common.loc[90, "datasets_reached"] == 1
    assert common.loc[90, "datasets_with_reference"] == 2
    assert common.loc[90, "mean_savings_pct_reached"] == pytest.approx(100 * 7 / 13)
