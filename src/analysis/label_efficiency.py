"""Label efficiency relative to fully labeled training runs."""

import pandas as pd

TARGETS_PCT = (90, 95, 99)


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
        "n_train",
        "n_labeled",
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


def threshold_reports(retention: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Find the first observed target crossing, even for nonmonotone curves.

    Savings use actual training counts. Means are conditional on reaching
    the target and must be read alongside the number of successful datasets.
    """
    keys = ["test_size", "strategy", "dataset_name"]
    rows = []
    for (test, strategy, dataset), curve in retention.groupby(keys):
        curve = curve.sort_values("label_fraction")
        # CV counts are means per fit, including uneven fold sizes.
        total = curve["n_train"].iloc[0]
        for reference, metric in [
            ("own", "retention_pct"),
            ("tabpfn_v2", "retention_vs_tabpfn_pct"),
        ]:
            values = curve[metric]
            for target in TARGETS_PCT:
                # Allow floating-point roundoff at an exact threshold.
                hits = curve[values.ge(target - 1e-10)]
                row = {
                    "test_size": test,
                    "strategy": strategy,
                    "dataset_name": dataset,
                    "reference": reference,
                    "target_pct": target,
                    "n_train": total,
                    "status": "no_reference" if values.isna().all() else "not_reached",
                    "min_label_fraction": None,
                    "labels_needed": None,
                    "labels_saved": None,
                    "savings_pct": float("nan"),
                }
                if not hits.empty:
                    first = hits.iloc[0]
                    count = first["n_labeled"]
                    row.update(
                        status="reached",
                        min_label_fraction=first["label_fraction"],
                        labels_needed=count,
                        labels_saved=total - count,
                        savings_pct=100 * (total - count) / total,
                    )
                rows.append(row)

    data = pd.DataFrame(rows)
    for column in ("n_train", "labels_needed", "labels_saved"):
        data[column] = pd.to_numeric(data[column])
        if data[column].dropna().mod(1).eq(0).all():
            data[column] = data[column].astype("Int64")
    summary = data.groupby(
        ["test_size", "strategy", "reference", "target_pct"], as_index=False
    ).agg(
        datasets=("dataset_name", "size"),
        datasets_with_reference=("status", lambda x: x.ne("no_reference").sum()),
        datasets_reached=("savings_pct", "count"),
        mean_savings_pct_reached=("savings_pct", "mean"),
        median_savings_pct_reached=("savings_pct", "median"),
    )
    return data, summary
