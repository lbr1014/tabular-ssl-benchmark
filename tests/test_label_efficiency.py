"""Check dataset-level ratios and missing fully labeled references."""

import pandas as pd
import pytest

from analysis.label_efficiency import retention_reports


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
    details, summary = retention_reports(data)
    assert details.retention_pct.iloc[:2].tolist() == pytest.approx([120, 50])
    assert pd.isna(details.retention_pct.iloc[-1])
    assert pd.isna(details.retention_vs_tabpfn_pct.iloc[-1])
    row = summary[(summary.test_size == 0.2) & (summary.strategy == graph)].iloc[0]
    assert row.mean_retention_pct == pytest.approx(85)
    assert row.mean_retention_vs_tabpfn_pct == pytest.approx(80)
    assert row.datasets_with_reference == row.datasets_with_tabpfn == 2
