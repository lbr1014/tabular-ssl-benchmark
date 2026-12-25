"""Common interface for bechmark learning methods.

Strategies use labeled and unlabeled training data. They either fit a
supplied base classifier or provide their own standalone classifier.
"""

from abc import ABC, abstractmethod
from typing import Any
from models.base import BenchmarkClassifier, FeatureMatrix, TargetArray


class SSLMethod(ABC):
    """Abstract interface for bechmark learning strategies.

    An SSL method receives a benchmark classifier together with labeled and
    unlabeled training samples and is responsible for fitting the classifier
    according to its semi-supervised learning strategy.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the stable identifier of the SSL method."""
        raise NotImplementedError

    @property
    @abstractmethod
    def params(self) -> dict[str, Any]:
        """Return the effective configuration of the learning strategy."""
        raise NotImplementedError

    @property
    @abstractmethod
    def requires_base_model(self) -> bool:
        """Return whether the SSL strategy requires a base classifier."""
        raise NotImplementedError

    def fit_with_coverage(
        self, *, model: BenchmarkClassifier | None, x_labeled: FeatureMatrix,
        y_labeled: TargetArray, x_unlabeled: FeatureMatrix,
    ) -> tuple[BenchmarkClassifier, int | None]:
        """Return the fitted classifier and the count of unlabeled rows assigned labels."""
        return self.fit(
            model=model, x_labeled=x_labeled, y_labeled=y_labeled, x_unlabeled=x_unlabeled,
        ), None

    def fit_with_diagnostics(
        self, *, model: BenchmarkClassifier | None, x_labeled: FeatureMatrix,
        y_labeled: TargetArray, x_unlabeled: FeatureMatrix,
    ) -> tuple[BenchmarkClassifier, int | None, dict[str, Any] | None]:
        """Include an optional iteration trace without storing state on the method."""
        fitted, covered = self.fit_with_coverage(
            model=model, x_labeled=x_labeled, y_labeled=y_labeled, x_unlabeled=x_unlabeled
        )
        return fitted, covered, None

    @abstractmethod
    def fit(
        self,
        *,
        model: BenchmarkClassifier | None,
        x_labeled: FeatureMatrix,
        y_labeled: TargetArray,
        x_unlabeled: FeatureMatrix,
    ) -> BenchmarkClassifier:
        """Fit a classifier using labeled and unlabeled training data.

        Args:
            model: Benchmark classifier to train or None for standaone methods.
            x_labeled: Feature matrix containing labeled training samples.
            y_labeled: Labels associated with the labeled training samples.
            x_unlabeled: Feature matrix containing unlabeled training samples.

        Returns:
            BenchmarkClassifier: Fitted benchmark classifier.
        """
