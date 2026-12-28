"""Optional local TabPFN classifier for the benchmark."""

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from models.base import FeatureMatrix
from models.sklearn_models import SklearnClassifier
from utils.seeds import SeedStream, derive_seed, validate_seed

V35_FILENAME = "tabpfn-v3.5-20260909.safetensors"
# Prior-Labs/tabpfn_3_5, base release. Fast and multiclass are different models.
V35_SHA256 = "ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3"


@lru_cache(maxsize=4)
def _checkpoint_digest(path: Path, size: int, modified_ns: int, changed_ns: int) -> str:
    """Cache per file revision to avoid re-reading weights on every fold."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class TabPFNBenchmarkClassifier(SklearnClassifier):
    """Expose the identity of the checkpoint used for local inference."""

    def __init__(self, estimator: Any, checkpoint_sha256: str, *, name: str = "tabpfn_v2") -> None:
        super().__init__(estimator, name=name)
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


def _resolve_device(device: str, variable: str = "TABPFN_V2_DEVICE") -> str:
    if device == "cpu":
        return device
    if device not in ("auto", "cuda") and not (
        device.startswith("cuda:") and device[5:].isascii() and device[5:].isdecimal()
    ):
        raise ValueError(f"{variable} must be auto, cpu, cuda, or cuda:<index>.")

    from torch import cuda

    index = int(device[5:]) if ":" in device else 0
    if cuda.is_available() and index < cuda.device_count():
        return f"cuda:{index}"
    if device == "auto":
        return "cpu"
    raise ValueError(f"{variable} is unavailable: {device}")


def create_tabpfn_v2(seed: int, *, force_cpu: bool = False) -> TabPFNBenchmarkClassifier:
    """Create the local TabPFN v2 classifier with explicit weights."""
    return _create_tabpfn("tabpfn_v2", seed, force_cpu=force_cpu)


def create_tabpfn_v3_5(seed: int, *, force_cpu: bool = False) -> TabPFNBenchmarkClassifier:
    """Create the local TabPFN 3.5 Base classifier with explicit weights."""
    return _create_tabpfn("tabpfn_v3_5", seed, force_cpu=force_cpu)


def _create_tabpfn(name: str, seed: int, *, force_cpu: bool) -> TabPFNBenchmarkClassifier:
    validate_seed(seed)
    modern = name == "tabpfn_v3_5"
    extra = "tabpfn-comparison" if modern else "tabpfn"

    try:
        from tabpfn import TabPFNClassifier
    except ImportError as exc:
        raise ValueError(
            f"TabPFN requires installing the benchmark with the [{extra}] extra."
        ) from exc

    try:
        from tabpfn.constants import ModelVersion
    except ImportError:
        ModelVersion = None  # tabpfn 2.0.9
    supports_v35 = hasattr(ModelVersion, "V3_5")
    if modern and not supports_v35:
        raise ValueError("TabPFN 3.5 requires the [tabpfn-comparison] extra.")

    variable = f"{name.upper()}_CHECKPOINT"
    checkpoint_path = os.environ.get(variable)
    if not checkpoint_path or not Path(checkpoint_path).is_file():
        raise ValueError(f"{variable} must point to a local {name} classifier checkpoint.")

    checkpoint = Path(checkpoint_path).resolve()
    stat = checkpoint.stat()
    digest = _checkpoint_digest(checkpoint, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if modern and (checkpoint.name != V35_FILENAME or digest != V35_SHA256):
        raise ValueError(f"{variable} must be the official TabPFN 3.5 Base file {V35_FILENAME}.")
    if not modern and (
        checkpoint.suffix.lower() == ".safetensors"
        or checkpoint.name.startswith(("tabpfn-v2.", "tabpfn-v3"))
        or digest == V35_SHA256
    ):
        raise ValueError(f"{variable} requires TabPFN v2 classifier weights.")

    device_var = f"{name.upper()}_DEVICE"
    requested = "cpu" if force_cpu else os.environ.get(device_var, "auto")
    device = _resolve_device(requested, device_var)

    # New releases renamed n_jobs. Both classifiers use one preprocessing worker.
    jobs = {"n_preprocessing_jobs": 1} if supports_v35 else {"n_jobs": 1}
    estimator = TabPFNClassifier(
        model_path=checkpoint,
        device=device,
        n_estimators=4,
        random_state=derive_seed(seed, SeedStream.MODEL),
        **jobs,
    )
    return TabPFNBenchmarkClassifier(estimator, digest, name=name)
