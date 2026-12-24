"""Split invariants for ordinary and grouped stratified CV."""

import numpy as np
import pandas as pd
import pytest

from datasets.split import create_ssl_split, profile_ids


def test_cv_label_budgets_are_nested_even_with_ties_and_rare_classes():
    y = np.repeat(["a", "b", "c"], [51, 51, 5])
    for fold in range(1, 6):
        previous = set()
        for fraction in (0.05, 0.1, 0.2, 0.5, 0.99, 1.0):
            split = create_ssl_split(y, fraction, 0.2, 1, 5, fold)
            current = set(split.labeled_indices)
            assert previous < current
            assert len(current) == int(len(split.train_indices) * fraction)
            assert set(y[split.labeled_indices]) == set(y)
            assert current.isdisjoint(split.unlabeled_indices)
            assert current.union(split.unlabeled_indices) == set(split.train_indices)
            previous = current
    with pytest.raises(ValueError, match="every class"):
        create_ssl_split(y, 0.01, 0.2, 1, 5, 1)


def test_cv_disjoint_exhaustive_stratified_and_repeatable():
    y = np.repeat([0, 1, 2], [52, 31, 19])
    splits = [create_ssl_split(y, 0.2, 0.2, 7, 5, i) for i in range(1, 6)]
    tests = np.concatenate([s.test_indices for s in splits])
    np.testing.assert_array_equal(np.sort(tests), np.arange(len(y)))
    for i, split in enumerate(splits, 1):
        full = create_ssl_split(y, 1.0, 0.2, 7, 5, i)
        repeat = create_ssl_split(y, 0.2, 0.2, 7, 5, i)
        np.testing.assert_array_equal(split.test_indices, full.test_indices)
        np.testing.assert_array_equal(split.labeled_indices, repeat.labeled_indices)
        assert not np.intersect1d(split.train_indices, split.test_indices).size
        combined = np.r_[split.labeled_indices, split.unlabeled_indices]
        np.testing.assert_array_equal(np.sort(combined), np.sort(split.train_indices))
        assert len(split.labeled_indices) == int(0.2 * len(split.train_indices))
        assert set(y[split.labeled_indices]) == {0, 1, 2}
        assert (abs(np.bincount(y[split.test_indices]) - np.bincount(y) / 5) < 1).all()
    assert not np.array_equal(
        splits[0].test_indices, create_ssl_split(y, 0.2, 0.2, 8, 5, 1).test_indices
    )


def test_cv_rejects_invalid_folds_and_unrepresented_classes():
    y = np.repeat([0, 1], [20, 4])
    with pytest.raises(ValueError, match="Every class"):
        create_ssl_split(y, 1.0, 0.2, 1, 5, 1)
    for fold in (None, 0, 6, True):
        with pytest.raises(ValueError, match="fold"):
            create_ssl_split(y, 1.0, 0.2, 1, 5, fold)


def test_profiles_ignore_index_and_match_missing_values():
    x = pd.DataFrame(
        {"number": [1, 1, 1, 2], "category": pd.Categorical([None, None, "b", "b"])},
        index=[1, 9, 1, 2],
    )
    assert profile_ids(x).tolist() == [0, 0, 1, 2]


def test_grouped_cv_keeps_conflicting_labels_together_and_preserves_unique_splits():
    y = np.tile([0, 1], 40)
    groups = np.repeat(np.arange(40), 2)
    tests = []
    for fold in range(1, 6):
        split = create_ssl_split(y, 0.1, 0.2, 1, 5, fold, groups)
        larger = create_ssl_split(y, 0.3, 0.2, 1, 5, fold, groups)
        assert set(split.labeled_indices) < set(larger.labeled_indices)
        assert set(groups[split.train_indices]).isdisjoint(groups[split.test_indices])
        tests.extend(split.test_indices)
        ordinary = create_ssl_split(y, 0.1, 0.2, 1, 5, fold)
        unique = create_ssl_split(y, 0.1, 0.2, 1, 5, fold, np.arange(len(y)))
        np.testing.assert_array_equal(ordinary.test_indices, unique.test_indices)
        np.testing.assert_array_equal(ordinary.labeled_indices, unique.labeled_indices)
    assert sorted(tests) == list(range(len(y)))
    with pytest.raises(ValueError, match="distinct profiles"):
        create_ssl_split(y, 1.0, 0.2, 1, 5, 1, np.zeros(len(y)))
