"""Paired comparisons on validated benchmark splits."""

import pandas as pd

PAIR = ["dataset_name", "label_fraction", "seed", "test_size"]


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
