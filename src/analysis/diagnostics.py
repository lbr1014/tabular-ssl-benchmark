"""Diagnostics computed before reducing folds and seeds."""

from collections import Counter

import numpy as np
import pandas as pd


def profile_report(results: pd.DataFrame, *, reload_data: bool = False) -> pd.DataFrame:
    """Count test rows with matching raw features in training, once per repetition.

    Every row appears in exactly one test fold. A profile occurring in multiple
    folds therefore has training matches for all its occurrences.
    """
    grouped = "cv_group_duplicates" in results and results.cv_group_duplicates.any()
    recorded = "cv_test_profiles" in results
    if not recorded and not reload_data:
        if grouped:
            raise ValueError("Missing grouped CV profile IDs.")
        return pd.DataFrame()
    if "cv_test_indices" not in results:
        raise ValueError("Profile audit requires recorded CV test indices.")

    rows = []
    for dataset, frame in results.groupby("dataset_name"):
        size = int(frame.n_train.iloc[0] + frame.n_test.iloc[0])
        known = {}
        if reload_data:
            from datasets.openml_loader import load_openml_dataset
            from datasets.split import profile_ids

            source = load_openml_dataset(int(frame.dataset_source_id.iloc[0]))
            checksum = source.metadata["openml_details"].get("md5_checksum")
            if not checksum or checksum != frame.dataset_checksum.iloc[0] or len(source.X) != size:
                raise ValueError(f"Cannot verify dataset for profile audit: {dataset}")
            known = dict(enumerate(profile_ids(source.X).tolist()))
        for seed, repetition in frame.groupby("seed"):
            seen = {}
            for row in repetition.itertuples():
                indices = row.cv_test_indices
                ids = row.cv_test_profiles if recorded else [known[i] for i in indices]
                if (
                    not isinstance(ids, list)
                    or len(ids) != len(indices)
                    or any(type(i) is not int or not 0 <= i < size for i in ids)
                    or seen.setdefault(row.fold, ids) != ids
                ):
                    raise ValueError(f"Invalid CV profile IDs: {row.experiment_id}")
            for row in repetition.drop_duplicates("fold").itertuples():
                for i, profile in zip(row.cv_test_indices, seen[row.fold]):
                    if known.setdefault(i, profile) != profile:
                        raise ValueError(f"Inconsistent CV profile IDs: {dataset}")
            fold_counts = Counter(profile for ids in seen.values() for profile in set(ids))
            matches = sum(fold_counts[i] > 1 for ids in seen.values() for i in ids)
            if grouped and matches:
                raise ValueError(f"Identical profiles cross grouped CV folds: {dataset}")
            rows.append(dict(
                dataset_name=dataset, seed=seed, samples=size, profiles=len(fold_counts),
                test_rows_matching_train=matches, overlap_pct=100 * matches / size,
            ))
    return pd.DataFrame(rows)


def self_training_report(results: pd.DataFrame) -> pd.DataFrame:
    """Count runs with no accepted labels only when unlabeled rows exist."""
    if "n_unlabeled_covered" not in results:
        return pd.DataFrame()
    data = results.loc[
        results.ssl_method.eq("self_training") & results.n_unlabeled.gt(0)
    ].copy()
    if data.empty:
        return pd.DataFrame()
    data["inactive"] = data.n_unlabeled_covered.eq(0)
    data["rounds"] = np.nan
    data["updates"] = np.nan
    data["reason"] = None
    if "self_training_trace" in data:
        counts = data.self_training_trace.map(lambda trace: trace["accepted"])
        data["rounds"] = counts.map(len)
        data["updates"] = counts.map(lambda values: sum(n > 0 for n in values))
        data["reason"] = data.self_training_trace.map(lambda trace: trace["stop_reason"])
    keys = ["dataset_name", "strategy", "label_fraction", "test_size"]
    summary = data.groupby(keys).agg(
        runs=("inactive", "size"), no_pseudo_labels=("inactive", "sum"),
        mean_attempts=("rounds", "mean"), mean_updates=("updates", "mean"),
        accepted=("n_unlabeled_covered", "sum"), available=("n_unlabeled", "sum"),
    )
    summary["inactive_pct"] = 100 * summary.no_pseudo_labels / summary.runs
    summary["coverage"] = summary.accepted / summary.available
    if "self_training_trace" in data:
        stops = data.groupby([*keys, "reason"]).size().unstack(fill_value=0)
        summary = summary.join(stops.add_prefix("stop_"))
    return summary.reset_index()
