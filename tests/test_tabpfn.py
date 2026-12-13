"""Tests for local TabPFN configuration without optional dependencies."""

import hashlib
import sys
from types import SimpleNamespace

import pytest

from models.tabpfn import _resolve_device
from benchmark import runner
from config.matrix import ExperimentSpec
from config.models import DatasetConfig, SSLMethodConfig

from models.factory import create_classifier
from utils.seeds import SeedStream, derive_seed


@pytest.mark.parametrize("count, expected", [(0, "cpu"), (1, "cuda:0")])
def test_tabpfn_factory_records_effective_checkpoint(monkeypatch, tmp_path, count, expected):
    """TabPFN should use an explicit local checkpoint and the model seed."""
    checkpoint = tmp_path / "tabpfn-v2-classifier.ckpt"
    checkpoint.write_bytes(b"test checkpoint")
    monkeypatch.setenv("TABPFN_V2_CHECKPOINT", str(checkpoint))
    monkeypatch.delenv("TABPFN_V2_DEVICE", raising=False)
    cuda = SimpleNamespace(is_available=lambda: bool(count), device_count=lambda: count)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))

    def fake_classifier(**params):
        assert params["model_path"] == checkpoint
        return SimpleNamespace(get_params=lambda deep=True: params.copy())

    monkeypatch.setitem(
        sys.modules, "tabpfn", SimpleNamespace(TabPFNClassifier=fake_classifier),
    )
    model = create_classifier("tabpfn_v2", seed=42)
    params = model.get_params()

    assert model.name == "tabpfn_v2"
    assert params["model_path"] == checkpoint.name
    assert params["device"] == model.execution_device == expected
    assert params["random_state"] == derive_seed(42, SeedStream.MODEL)
    assert params["checkpoint_sha256"] == hashlib.sha256(b"test checkpoint").hexdigest()


def test_device_overrides(monkeypatch):
    cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 2)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    assert _resolve_device("cpu") == "cpu"
    assert _resolve_device("cuda") == "cuda:0"
    assert _resolve_device("cuda:1") == "cuda:1"
    for invalid in ("cuda:2", "cuda:-1", "gpu"):
        with pytest.raises(ValueError):
            _resolve_device(invalid)


def test_auto_restarts_on_cpu_after_cuda_oom(monkeypatch, mixed_dataset):
    class OutOfMemoryError(RuntimeError):
        pass

    cuda = SimpleNamespace(OutOfMemoryError=OutOfMemoryError)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.delenv("TABPFN_V2_DEVICE", raising=False)
    spec = ExperimentSpec(
        dataset=DatasetConfig(name=mixed_dataset.name, openml_id=1),
        model_name="tabpfn_v2", ssl_method=SSLMethodConfig(name="supervised"),
        label_fraction=0.5, seed=42, test_size=0.2,
    )
    gpu = SimpleNamespace(execution_device="cuda:0")
    monkeypatch.setattr(runner, "create_classifier", lambda *args, **kwargs: gpu)

    def cpu_model(seed, *, force_cpu):
        assert force_cpu and seed == spec.seed
        return SimpleNamespace(execution_device="cpu")

    def execute(*, model, **kwargs):
        if model is gpu:
            raise OutOfMemoryError
        return model.execution_device

    monkeypatch.setattr(runner, "create_tabpfn_v2", cpu_model)
    monkeypatch.setattr(runner, "run_experiment", execute)
    with pytest.warns(RuntimeWarning, match="Retrying"):
        assert runner.run_experiment_spec(spec, mixed_dataset) == "cpu"
    monkeypatch.setenv("TABPFN_V2_DEVICE", "cuda")
    with pytest.raises(OutOfMemoryError):
        runner.run_experiment_spec(spec, mixed_dataset)
