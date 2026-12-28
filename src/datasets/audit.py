"""Screen candidate datasets without fitting or scoring any classifier."""

from itertools import product

import numpy as np
from sklearn.utils.multiclass import type_of_target

from config.models import BenchmarkConfig
from datasets.dataset import TabularDataset
from datasets.preprocessing import create_tabular_preprocessor, transform_tabular
from datasets.split import create_ssl_split, profile_ids


def describe_dataset(dataset: TabularDataset) -> dict:
    """Characterize raw predictors, including repeated and conflicting profiles."""
    x, y = dataset.X, dataset.y
    counts = y.value_counts()
    counts = counts[counts > 0]
    profiles = profile_ids(x)
    conflicts = y.groupby(profiles).nunique().gt(1)
    unique = x.nunique(dropna=False)
    # A one-to-one recoding of the target would make the task trivial.
    copies = [
        column for column in unique.index[unique.eq(len(counts))]
        if x[column].groupby(y, observed=True).nunique(dropna=False).eq(1).all()
    ]
    return {
        "source_name": dataset.name,
        "version": dataset.source_version,
        "checksum": dataset.metadata.get("openml_details", {}).get("md5_checksum"),
        "target": dataset.target_name,
        "samples": len(x),
        "features": x.shape[1],
        "numeric": len(dataset.numerical_features),
        "categorical": len(dataset.categorical_features),
        "classes": len(counts),
        "minority_count": int(counts.min()),
        "minority_share": float(counts.min() / len(x)),
        "imbalance_ratio": float(counts.max() / counts.min()),
        "missing_pct": 100 * x.isna().to_numpy().mean(),
        "constant_features": int(unique.eq(1).sum()),
        "unique_categorical": ", ".join(
            c for c in dataset.categorical_features if unique[c] == len(x)
        ),
        "target_copies": ", ".join(copies),
        "profiles": len(conflicts),
        "duplicate_rows": len(x) - len(conflicts),
        "conflicting_profiles": int(conflicts.sum()),
    }


def audit_partitions(dataset: TabularDataset, config: BenchmarkConfig) -> list[dict]:
    """Exercise each real split and labeled-only preprocessing pipeline once."""
    x, y = dataset.X, dataset.y
    if type_of_target(y) not in {"binary", "multiclass"}:
        raise ValueError("A discrete classification target is required.")
    base_methods = {m.name for m in config.ssl_methods if m.requires_base_model}
    tabpfn = bool(base_methods) and "tabpfn_v2" in config.models
    # Defaults of the project's pinned tabpfn 2.0.9 classifier.
    if tabpfn and y.nunique() > 10:
        raise ValueError("TabPFN v2 supports at most 10 classes.")
    profiles = profile_ids(x)
    folds = range(1, config.cv_folds + 1) if config.cv_folds else (None,)
    rows = []
    for seed, fold, fraction in product(config.seeds, folds, config.label_fractions):
        try:
            split = create_ssl_split(
                y, fraction, config.test_size, seed, config.cv_folds, fold,
                groups=profiles if config.cv_group_duplicates else None,
            )
            train, test = split.train_indices, split.test_indices
            labeled = split.labeled_indices
            # Self-Training can eventually fit the entire training partition.
            max_fit = len(train) if "self_training" in base_methods else len(labeled)
            if tabpfn and max_fit > 10_000:
                raise ValueError("Potential TabPFN v2 fit exceeds 10,000 rows.")
            pipeline = create_tabular_preprocessor(
                dataset.numerical_features, dataset.categorical_features,
            )
            pipeline.fit(x.iloc[labeled])
            width = len(pipeline.get_feature_names_out())
            if tabpfn and width > 500:
                raise ValueError(f"TabPFN v2 limit exceeded by {width} encoded features.")
            for indices in (labeled, split.unlabeled_indices, test):
                if len(indices) and not np.isfinite(transform_tabular(pipeline, x.iloc[indices])).all():
                    raise ValueError("Non-finite transformed features.")
            matches = np.isin(profiles[test], profiles[train]).sum()
            if config.cv_group_duplicates and matches:
                raise ValueError("Identical profiles cross grouped folds.")
            rows.append({
                "seed": seed, "fold": fold, "label_fraction": fraction,
                "n_train": len(train), "n_test": len(test), "n_labeled": len(labeled),
                "min_labeled_per_class": int(np.unique(y.iloc[labeled], return_counts=True)[1].min()),
                "encoded_features": width, "test_rows_matching_train": int(matches),
                "tabpfn_cpu_limit_risk": tabpfn and max_fit > 1_000,
            })
        except (ValueError, TypeError) as exc:
            raise ValueError(f"seed={seed}, fold={fold}, fraction={fraction}: {exc}") from exc
    return rows
