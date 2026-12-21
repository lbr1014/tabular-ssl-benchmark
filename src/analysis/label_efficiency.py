"""Label efficiency relative to fully labeled training runs."""

import pandas as pd


def retention_reports(details: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divide seed-averaged F1 scores within each dataset, then weight datasets equally.

    The common reference is supervised TabPFN v2 at 100% labels. A missing
    or zero denominator leaves retention undefined. Scores above 100% are
    retained because a fully labeled classifier is not a theoretical ceiling.
    """
    keys = ["dataset_name", "test_size"]
    columns = [
        *keys,
        "strategy",
        "label_fraction",
        "f1_macro",
        "full_label_reference",
        "full_label_f1",
    ]
    common = details.loc[
        details["label_fraction"].eq(1)
        & details["strategy"].eq("supervised / tabpfn_v2"),
        [*keys, "f1_macro"],
    ].rename(columns={"f1_macro": "full_tabpfn_f1"})
    data = details[columns].merge(common, on=keys, how="left", validate="many_to_one")
    for metric, reference in [
        ("retention_pct", "full_label_f1"),
        ("retention_vs_tabpfn_pct", "full_tabpfn_f1"),
    ]:
        denominator = data[reference].where(data[reference].gt(0))
        data[metric] = data["f1_macro"].div(denominator).mul(100)

    summary = data.groupby(
        ["test_size", "label_fraction", "strategy"], as_index=False
    ).agg(
        datasets=("dataset_name", "size"),
        full_label_reference=("full_label_reference", "first"),
        datasets_with_reference=("retention_pct", "count"),
        mean_retention_pct=("retention_pct", "mean"),
        datasets_with_tabpfn=("retention_vs_tabpfn_pct", "count"),
        mean_retention_vs_tabpfn_pct=("retention_vs_tabpfn_pct", "mean"),
    )
    return data, summary
