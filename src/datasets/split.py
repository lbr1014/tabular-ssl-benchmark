"""Utilities for reproducible semi-supervised data splitting.

This module provides the data splitting logic used by the benchmark.
Each dataset is first divided into training and test sets. The training
set is then divided into labelled and unlabelled subsets according to
the requested label fraction.
"""

from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache
from itertools import islice

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

from utils.partitions import validate_fold
from utils.seeds import derive_seed, validate_seed


class SplitSeedStream(IntEnum):
    """Random seed streams used during dataset splitting."""

    TRAIN_TEST = 0
    LABELED_UNLABELED = 1

@dataclass(frozen=True)
class DatasetSplit:
    """Container for a semi-supervised dataset split."""

    train_indices: np.ndarray
    test_indices: np.ndarray
    labeled_indices: np.ndarray
    unlabeled_indices: np.ndarray


def profile_ids(features: pd.DataFrame) -> np.ndarray:
    """Identify exact raw feature matches, excluding the index and target."""
    return pd.MultiIndex.from_frame(features).factorize(sort=False)[0]


@lru_cache(maxsize=16)
def _group_assignment(
    codes: tuple[int, ...], groups: tuple[int, ...], folds: int, seed: int
) -> np.ndarray:
    """Share one assignment across all budgets and methods in a repetition."""
    y = np.asarray(codes)
    _, group_ids = np.unique(groups, return_inverse=True)
    for label in np.unique(y):
        if len(np.unique(group_ids[y == label])) < folds:
            raise ValueError("Every class needs at least cv_folds distinct profiles.")
    # Permute group IDs to break ties reproducibly without moving any label
    # or changing the class composition of any group.
    ids = np.random.default_rng(seed).permutation(group_ids.max() + 1)[group_ids]
    assignment = np.zeros(len(y), dtype=int)
    splitter = StratifiedGroupKFold(n_splits=folds)
    for i, (_, test) in enumerate(splitter.split(assignment, y, ids), start=1):
        if len(np.unique(y[test])) != len(np.unique(y)):
            raise ValueError("Grouped CV cannot represent every class in every test fold.")
        assignment[test] = i
    assignment.flags.writeable = False
    return assignment


def create_ssl_split(
    y: np.ndarray,
    label_fraction: float,
    test_size: float,
    seed: int,
    cv_folds: int | None = None,
    fold: int | None = None,
    groups: np.ndarray | None = None,
) -> DatasetSplit:
    """Create reproducible train, test, labelled, and unlabelled splits.
    
    Args:
        y (np.ndarray): One dimension array of target labels.
        label_fraction (float): Fraction of labelled training samples.
        test_size (float): Fraction of samples reserved for testing.
        seed (int): Random seed for reproducibility.
        cv_folds: Number of stratified folds, or None for holdout.
        fold: One-based test fold within this seed's partition.
        groups: Optional profile IDs kept together in a CV test fold.
        
    Returns:
        DatasetSplit: A dataclass containing the indices for the train, 
                      test, labelled, and unlabelled splits.
    """
    
    y = np.asarray(y)

    validate_seed(seed)
    validate_fold(test_size, cv_folds, fold, groups is not None)
    
    _validate_split_inputs(
        y=y,
        label_fraction=label_fraction,
        test_size=test_size,
    )

    indices = np.arange(len(y))
    
    train_test_seed = derive_seed(
        seed,
        SplitSeedStream.TRAIN_TEST,
    )

    labeled_seed = derive_seed(
        seed,
        SplitSeedStream.LABELED_UNLABELED,
    )

    if cv_folds is None:
        train_indices, test_indices = train_test_split(
            indices, test_size=test_size, random_state=train_test_seed, stratify=y
        )
    else:
        if np.unique(y, return_counts=True)[1].min() < cv_folds:
            raise ValueError("Every class needs at least cv_folds samples.")
        if groups is not None and np.shape(groups) != y.shape:
            raise ValueError("Expected one profile ID per sample.")
        if groups is not None and len(np.unique(groups)) < len(y):
            codes = np.unique(y, return_inverse=True)[1]
            assignment = _group_assignment(
                tuple(codes), tuple(groups), cv_folds, train_test_seed
            )
            train_indices = indices[assignment != fold]
            test_indices = indices[assignment == fold]
        else:
            # Preserve the original partitions on datasets without duplicates.
            splitter = StratifiedKFold(cv_folds, shuffle=True, random_state=train_test_seed)
            train_indices, test_indices = next(islice(splitter.split(indices, y), fold - 1, fold))
        labeled_seed = derive_seed(labeled_seed, fold)

    classes = np.unique(y)
    if not all(
        np.array_equal(np.unique(y[partition]), classes)
        for partition in (train_indices, test_indices)
    ):
        raise ValueError("Both training and test partitions must contain every class.")

    if cv_folds is not None:
        labeled_indices, unlabeled_indices = _nested_label_split(
            train_indices, y, label_fraction, labeled_seed
        )
    elif label_fraction == 1.0:
        labeled_indices = train_indices.copy()
        unlabeled_indices = np.array([], dtype=int)
    else:
        try:
            labeled_indices, unlabeled_indices = train_test_split(
                train_indices,
                train_size=label_fraction,
                random_state=labeled_seed,
                stratify=y[train_indices],
            )
        except ValueError as exc:
            raise ValueError(
                f"Cannot stratify the labeled split at label_fraction={label_fraction}: {exc}"
            ) from exc

        if not np.array_equal(np.unique(y[labeled_indices]), classes):
            raise ValueError(
                f"The labeled split at label_fraction={label_fraction} must contain every class."
            )

    return DatasetSplit(
        train_indices=train_indices,
        test_indices=test_indices,
        labeled_indices=labeled_indices,
        unlabeled_indices=unlabeled_indices,
    )


def _nested_label_split(
    train: np.ndarray, y: np.ndarray, fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Grow one stratified labeled set per fold, preserving all smaller budgets.

    Randomize examples once. Give each class one label, then allocate each
    additional label to the class furthest below its proportional quota.
    Randomizing the class order resolves equal deficits reproducibly.
    """
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(train)
    budget = int(len(train) * fraction)
    if budget == len(train):
        return shuffled, shuffled[:0]

    classes, codes = np.unique(y[shuffled], return_inverse=True)
    codes = rng.permutation(len(classes))[codes]
    counts = np.bincount(codes).astype(np.int64)
    if budget < len(counts):
        raise ValueError(f"label_fraction={fraction} cannot cover every class.")
    quotas = np.ones_like(counts)
    for size in range(len(counts) + 1, budget + 1):
        deficit = size * counts - len(train) * quotas
        quotas[deficit.argmax()] += 1

    # Take the first quota[c] shuffled examples in each class, preserving
    # their random order for both training and pseudo-labeling.
    selected = np.zeros(len(train), dtype=bool)
    by_class = np.argsort(codes, kind="stable")
    for start, quota in zip(np.cumsum(counts) - counts, quotas):
        selected[by_class[start:start + quota]] = True
    return shuffled[selected], shuffled[~selected]


def _validate_split_inputs(
    y: np.ndarray,
    label_fraction: float,
    test_size: float,
) -> None:
    """Validate inputs used to construct a semi-supervised split.

    Args:
        y (np.ndarray): One dimension array of target labels.
        label_fraction (float): Fraction of labelled training samples.
        test_size (float): Fraction of samples reserved for testing.

    """
    if y.ndim != 1:
        raise ValueError("y must be a one-dimensional array.")

    if len(y) == 0:
        raise ValueError("y must contain at least one sample.")

    if len(np.unique(y)) < 2:
        raise ValueError("y must contain at least two classes.")

    if not 0 < label_fraction <= 1:
        raise ValueError("label_fraction must be in the interval (0, 1].")

    if not 0 < test_size < 1:
        raise ValueError("test_size must be in the interval (0, 1).")
