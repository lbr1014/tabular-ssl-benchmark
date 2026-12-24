"""Shared validation and fingerprints for experimental partitions."""

import hashlib

import numpy as np


def format_fraction(value: float) -> str:
    """Preserve distinct configured fractions in specification and result IDs."""
    return repr(float(value)).removesuffix(".0")


def validate_fold(
    test_size: float, cv_folds: int | None, fold: int | None, grouped: bool = False
) -> None:
    """Check a concrete, one-based fold or a holdout without fold metadata."""
    if type(grouped) is not bool or (grouped and cv_folds is None):
        raise ValueError("cv_group_duplicates must be boolean and requires CV when enabled.")
    if cv_folds is None:
        if fold is not None:
            raise ValueError("fold requires cv_folds.")
        return
    if type(cv_folds) is not int or cv_folds < 2 or test_size != 1 / cv_folds:
        raise ValueError("CV requires cv_folds >= 2 and test_size = 1 / cv_folds.")
    if type(fold) is not int or not 1 <= fold <= cv_folds:
        raise ValueError("fold must be an integer from 1 to cv_folds.")


def fingerprint(indices: np.ndarray | list[int]) -> str:
    """Hash ordered positional indices consistently across platforms."""
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()
