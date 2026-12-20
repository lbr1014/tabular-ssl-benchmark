"""Run-level validation of exported counts and checkpoint identities."""

import pytest

from analysis.validation import validate_run_metadata


@pytest.fixture
def record():
    return dict(
        experiment_id="sample",
        dataset_name="data",
        model_name="tabpfn_v2",
        test_size=0.2,
        label_fraction=0.3,
        n_train=9,
        n_test=3,
        n_labeled=2,
        n_unlabeled=7,
        model_params={"checkpoint_sha256": "a" * 64},
    )


def test_rounding_full_labels_and_optional_models(record):
    validate_run_metadata(
        [
            record,
            dict(record, label_fraction=1, n_labeled=9, n_unlabeled=0),
            dict(record, model_name=None, model_params=None),
        ]
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"n_test": True},
        {"n_labeled": 2.0},
        {"n_train": None},
        {"n_unlabeled": -1},
        {"n_unlabeled": 6},
        {"n_test": 2},
        {"n_labeled": 3, "n_unlabeled": 6},
        {"label_fraction": 1.0},
    ],
)
def test_invalid_counts(record, changes):
    with pytest.raises(ValueError, match="sample"):
        validate_run_metadata([dict(record, **changes)])


def test_dataset_size_changes_between_seeds(record):
    other = dict(record, n_train=8, n_unlabeled=6, seed=2)
    with pytest.raises(ValueError, match="dataset size"):
        validate_run_metadata([record, other])


@pytest.mark.parametrize("digest", [None, "a" * 63, "z" * 64, "b" * 64])
def test_missing_invalid_or_different_checkpoint(record, digest):
    other = dict(
        record, dataset_name="other", model_params={"checkpoint_sha256": digest}
    )
    with pytest.raises(ValueError, match="checkpoint"):
        validate_run_metadata([record, other])
