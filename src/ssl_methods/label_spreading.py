"""Graph-based label spreading for semi-supervised classification."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.semi_supervised import LabelSpreading

from models.base import BenchmarkClassifier, FeatureMatrix, TargetArray
from models.sklearn_models import SklearnClassifier
from ssl_methods.base import SSLMethod


class LabelSpreadingClassifier(SklearnClassifier):
    """Expose original labels and handle queries without graph support."""

    def __init__(self, estimator: LabelSpreading, encoder: LabelEncoder) -> None:
        super().__init__(estimator, name="label_spreading")
        self._encoder = encoder

    @property
    def classes_(self) -> np.ndarray:
        return self._encoder.classes_

    def predict(self, X: FeatureMatrix) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def propagated_count(self, n_labeled: int) -> int:
        distributions = self._estimator.label_distributions_[n_labeled:]
        return int(np.count_nonzero(distributions.sum(axis=1) > 0))

    def predict_proba(self, X: FeatureMatrix) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            probabilities = super().predict_proba(X)

        # A query with no reachable labeled neighbors has no class evidence.
        unsupported = ~np.isfinite(probabilities).all(axis=1)
        unsupported |= probabilities.sum(axis=1) == 0
        probabilities[unsupported] = 1.0 / len(self.classes_)
        return probabilities


@dataclass(frozen=True)
class LabelSpreadingMethod(SSLMethod):
    """Propagate labels over a graph built exclusively from training rows."""

    kernel: str = "knn"
    n_neighbors: int = 7
    alpha: float = 0.2
    max_iterations: int = 30
    gamma: float = 20.0
    tol: float = 0.001

    @property
    def name(self) -> str:
        return "label_spreading"

    @property
    def requires_base_model(self) -> bool:
        return False

    @property
    def params(self) -> dict[str, object]:
        return {
            "kernel": self.kernel,
            "n_neighbors": self.n_neighbors,
            "alpha": self.alpha,
            "max_iterations": self.max_iterations,
            "gamma": self.gamma,
            "tol": self.tol,
        }

    def __post_init__(self) -> None:
        if self.kernel not in ("knn", "rbf"):
            raise ValueError("kernel must be 'knn' or 'rbf'.")

        for name in ("n_neighbors", "max_iterations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value < 1:
                raise ValueError(f"{name} must be at least 1.")

        for name in ("alpha", "gamma", "tol"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric.")
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")

        if self.alpha >= 1:
            raise ValueError("alpha must be less than 1.")

    def fit(
        self,
        *,
        model: BenchmarkClassifier | None,
        x_labeled: FeatureMatrix,
        y_labeled: TargetArray,
        x_unlabeled: FeatureMatrix,
    ) -> LabelSpreadingClassifier:
        """Fit the graph and retain the original class labels for evaluation."""
        if model is not None:
            raise ValueError("Label Spreading does not accept a base model.")

        encoder = LabelEncoder()
        labeled_targets = encoder.fit_transform(y_labeled)
        targets = np.concatenate(
            (labeled_targets, np.full(len(x_unlabeled), -1, dtype=int)),
        )
        features = np.concatenate((x_labeled, x_unlabeled), axis=0)

        estimator = LabelSpreading(
            kernel=self.kernel,
            n_neighbors=min(self.n_neighbors, len(features)),
            alpha=self.alpha,
            max_iter=self.max_iterations,
            gamma=self.gamma,
            tol=self.tol,
            n_jobs=1,
        )
        classifier = LabelSpreadingClassifier(estimator, encoder)
        classifier.fit(features, targets)
        return classifier

    def fit_with_coverage(
        self, *, model: BenchmarkClassifier | None, x_labeled: FeatureMatrix,
        y_labeled: TargetArray, x_unlabeled: FeatureMatrix,
    ) -> tuple[BenchmarkClassifier, int]:
        fitted = self.fit(
            model=model, x_labeled=x_labeled, y_labeled=y_labeled, x_unlabeled=x_unlabeled,
        )
        return fitted, fitted.propagated_count(len(x_labeled))
