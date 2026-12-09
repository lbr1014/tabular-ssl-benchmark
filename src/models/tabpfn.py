"""Optional local TabPFN classifier for the benchmark."""

import hashlib
import os
from pathlib import Path
from typing import Any

import numpy as np

from models.base import FeatureMatrix
from models.sklearn_models import SklearnClassifier
from utils.seeds import SeedStream, derive_seed, validate_seed


class TabPFNBenchmarkClassifier(SklearnClassifier):
    """Expose the identity of the checkpoint used for local inference."""

    def __init__(self, estimator: Any, checkpoint_sha256: str) -> None:
        super().__init__(estimator, name="tabpfn_v2")
        self._checkpoint_sha256 = checkpoint_sha256

    def predict_proba(self, X: FeatureMatrix) -> np.ndarray:
        """Normalize single-precision probabilities in float64 for scoring."""
        probabilities = super().predict_proba(X).astype(np.float64)
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    @property
    def execution_device(self) -> str:
        return str(self._estimator.get_params()["device"])

    def get_params(self) -> dict[str, object]:
        params = super().get_params()
        params["model_path"] = Path(params["model_path"]).name
        params["checkpoint_sha256"] = self._checkpoint_sha256
        return params


def create_tabpfn_v2(seed: int) -> TabPFNBenchmarkClassifier:
    """Create the local TabPFN v2 classifier with explicit weights."""
    validate_seed(seed)

    try:
        from tabpfn import TabPFNClassifier
    except ImportError as exc:
        raise ValueError(
            'TabPFN requires installing the benchmark with the [tabpfn] extra.'
        ) from exc

    checkpoint_path = os.environ.get("TABPFN_V2_CHECKPOINT")
    if not checkpoint_path or not Path(checkpoint_path).is_file():
        raise ValueError(
            "TABPFN_V2_CHECKPOINT must point to a local TabPFN v2 classifier checkpoint."
        )

    checkpoint = Path(checkpoint_path).resolve()
    digest = hashlib.sha256()
    with checkpoint.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    device = os.environ.get("TABPFN_V2_DEVICE", "cpu")
    if device != "cpu" and device != "cuda" and not (
        device.startswith("cuda:") and device[5:].isascii() and device[5:].isdecimal()
    ):
        raise ValueError("TABPFN_V2_DEVICE must be cpu, cuda, or cuda:<index>.")
    if device.startswith("cuda"):
        from torch import cuda

        index = int(device[5:]) if ":" in device else 0
        if index >= cuda.device_count():
            raise ValueError(f"TABPFN_V2_DEVICE is unavailable: {device}")
        device = f"cuda:{index}"

    estimator = TabPFNClassifier(
        model_path=checkpoint,
        device=device,
        n_estimators=4,
        n_jobs=1,
        random_state=derive_seed(seed, SeedStream.MODEL),
    )
    return TabPFNBenchmarkClassifier(estimator, digest.hexdigest())
