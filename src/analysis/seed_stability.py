"""Descriptive sensitivity to the root seed, not additional dataset replicates."""

import numpy as np
import pandas as pd

from analysis.statistics import TIE_TOLERANCE

F1_RANK_DECIMALS = 10


def seed_reports(
    group: pd.DataFrame, eligible: pd.Index, deltas: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize one validated budget and test size across datasets and seeds.

    Rank strategies within each dataset and seed before averaging over datasets.
    This differs from ranking the seed-averaged scores in comparison.csv.
    Each leave-one-out value excludes the seed named on that row.
    """
    scores = group.pivot(
        index=["dataset_name", "seed"], columns="strategy", values="f1_macro"
    )[eligible]
    ranks = scores.round(F1_RANK_DECIMALS).rank(axis=1, ascending=False)
    seed_scores = scores.groupby(level="seed").mean()
    seed_ranks = ranks.groupby(level="seed").mean()
    gains = deltas.groupby(level="seed").mean().reindex_like(seed_scores)
    n = len(seed_scores)
    index = pd.MultiIndex.from_product(
        [seed_scores.index, eligible], names=["seed", "strategy"]
    )
    details = pd.DataFrame(index=index)
    details["mean_f1_macro"] = seed_scores.to_numpy().ravel()
    details["mean_dataset_rank"] = seed_ranks.to_numpy().ravel()
    details["mean_ssl_gain"] = gains.to_numpy().ravel()
    for metric in ("mean_f1_macro", "mean_ssl_gain"):
        values = details[metric]
        details[f"{metric}_without_seed"] = (
            (values.groupby(level="strategy").transform("sum") - values) / (n - 1)
            if n > 1
            else np.nan
        )

    summary = details.groupby(level="strategy").agg(
        seeds=("mean_f1_macro", "size"),
        mean_f1_macro=("mean_f1_macro", "mean"),
        std_f1_across_seeds=("mean_f1_macro", "std"),
        min_f1=("mean_f1_macro", "min"),
        max_f1=("mean_f1_macro", "max"),
        std_rank_across_seeds=("mean_dataset_rank", "std"),
        min_rank=("mean_dataset_rank", "min"),
        max_rank=("mean_dataset_rank", "max"),
        mean_ssl_gain=("mean_ssl_gain", "mean"),
        std_ssl_gain=("mean_ssl_gain", "std"),
        min_gain_without_seed=("mean_ssl_gain_without_seed", "min"),
        max_gain_without_seed=("mean_ssl_gain_without_seed", "max"),
    )
    # Averaging first can hide opposing changes on different datasets.
    summary["mean_within_dataset_f1_std"] = (
        scores.groupby(level="dataset_name").std().mean()
    )
    summary["datasets"] = scores.index.get_level_values("dataset_name").nunique()
    summary["seeds_improved_pct"] = (
        gains.gt(TIE_TOLERANCE).mean().mul(100).where(gains.count().gt(1))
    )
    settings = {key: group[key].iloc[0] for key in ("label_fraction", "test_size")}
    return details.reset_index().assign(**settings), summary.reset_index().assign(
        **settings
    )
