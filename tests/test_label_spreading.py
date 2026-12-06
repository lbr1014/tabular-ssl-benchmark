"""Tests for the standalone Label Spreading strategy."""

import numpy as np
import pytest

from ssl_methods.factory import create_ssl_method


@pytest.mark.parametrize("with_unlabeled", [True, False])
def test_label_spreading_preserves_original_classes(with_unlabeled):
    """Encoded class labels must be distinct from the unlabeled sentinel."""
    method = create_ssl_method(
        "label_spreading",
        n_neighbors=2 if with_unlabeled else 1,
    )
    queries = np.array([[-0.9], [0.9]])
    model = method.fit(
        model=None,
        x_labeled=np.array([[-1.0], [1.0]]),
        y_labeled=np.array([-1, 5]),
        x_unlabeled=queries if with_unlabeled else queries[:0],
    )

    assert not method.requires_base_model
    np.testing.assert_array_equal(model.classes_, [-1, 5])
    np.testing.assert_allclose(model.predict_proba(queries).sum(axis=1), 1.0)
    np.testing.assert_array_equal(model.predict(queries), [-1, 5])


def test_label_spreading_disconnected_query_has_finite_probabilities():
    """Queries whose neighbors have no labels should receive a uniform prior."""
    model = create_ssl_method("label_spreading", n_neighbors=1).fit(
        model=None,
        x_labeled=np.array([[0.0], [1.0]]),
        y_labeled=np.array(["a", "b"]),
        x_unlabeled=np.array([[10.0]]),
    )

    np.testing.assert_allclose(model.predict_proba([[10.0]]), [[0.5, 0.5]])
