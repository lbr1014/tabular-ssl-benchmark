"""Paired comparisons on validated benchmark splits."""

from itertools import permutations

import pandas as pd

from analysis.statistics import paired_bootstrap_ci

PAIR = ["dataset_name", "label_fraction", "seed", "test_size"]
TIE_TOLERANCE = 1e-10


def pairwise_f1(scores: pd.DataFrame) -> pd.DataFrame:
    """Count dataset wins for each ordered pair of seed-averaged F1 columns."""
    rows = []
    for strategy, reference in permutations(scores.columns, 2):
        delta = (scores[strategy] - scores[reference]).dropna()
        rows.append(
            (
                strategy,
                reference,
                len(delta),
                (delta > TIE_TOLERANCE).sum(),
                (delta.abs() <= TIE_TOLERANCE).sum(),
                (delta < -TIE_TOLERANCE).sum(),
                delta.mean(),
                *paired_bootstrap_ci(delta),
            )
        )
    return pd.DataFrame(
        rows,
        columns=[
            "strategy",
            "reference",
            "datasets",
            "wins",
            "ties",
            "losses",
            "mean_f1_delta",
            "mean_f1_delta_ci95_low",
            "mean_f1_delta_ci95_high",
        ],
    )


def add_tabpfn_reference(results: pd.DataFrame) -> pd.DataFrame:
    """Subtract supervised TabPFN v2 at the same budget before averaging seeds."""
    baseline = results["ssl_method"].eq("supervised") & results["model_name"].eq(
        "tabpfn_v2"
    )
    reference = results.loc[baseline, [*PAIR, "f1_macro"]].rename(
        columns={"f1_macro": "tabpfn_f1"}
    )
    paired = results.merge(reference, on=PAIR, how="left", validate="many_to_one")
    paired["f1_delta_vs_tabpfn"] = paired["f1_macro"] - paired["tabpfn_f1"]
    return paired
