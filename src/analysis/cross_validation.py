"""Reduce stratified test folds to one observation per dataset and root seed."""

import pandas as pd

from analysis.comparisons import PAIR


def summarize_folds(results: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Equal-weight fold means, including times and sample counts per fit.

    Full-label and TabPFN differences are already paired within each fold.
    Pool coverage over unlabeled training appearances, which can differ by fold.
    Preserve the fold standard deviation separately from across-seed variation.
    """
    keys = [*PAIR, "cv_folds", "strategy", "ssl_method", "model_name"]
    groups = results.groupby(keys, dropna=False, sort=False)
    folds = groups["cv_folds"].first()
    if not (groups["fold"].nunique().eq(folds) & groups.size().eq(folds)).all():
        raise ValueError("Incomplete CV fold groups.")
    columns = [
        *metrics,
        "n_train",
        "n_test",
        "n_labeled",
        "n_unlabeled",
        "n_classes",
        "minority_class_share",
        "full_label_f1",
        "f1_delta_vs_full",
        "tabpfn_f1",
        "f1_delta_vs_tabpfn",
    ]
    summary = groups[columns].mean()
    if "n_unlabeled_covered" in results:
        summary["n_unlabeled_covered"] = groups["n_unlabeled_covered"].mean()
        summary["ssl_coverage"] = summary["n_unlabeled_covered"].div(
            summary["n_unlabeled"].where(summary["n_unlabeled"].gt(0))
        )
    summary["full_label_reference"] = groups["full_label_reference"].first()
    summary["fold_f1_std"] = groups["f1_macro"].std()
    summary["execution_device"] = groups["execution_device"].agg(execution_devices)
    return summary.reset_index()


def execution_devices(devices: pd.Series) -> str | None:
    """Preserve distinct device names across folds, seeds and datasets."""
    names = {name for value in devices.dropna() for name in value.split(", ")}
    return ", ".join(sorted(names)) or None
