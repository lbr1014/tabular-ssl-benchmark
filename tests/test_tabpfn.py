"""Tests for local TabPFN configuration without optional dependencies."""

import hashlib
import sys
from types import SimpleNamespace

from models.factory import create_classifier
from utils.seeds import SeedStream, derive_seed


def test_tabpfn_factory_records_effective_checkpoint(monkeypatch, tmp_path):
    """TabPFN should use an explicit local checkpoint and the model seed."""
    checkpoint = tmp_path / "tabpfn-v2-classifier.ckpt"
    checkpoint.write_bytes(b"test checkpoint")
    monkeypatch.setenv("TABPFN_V2_CHECKPOINT", str(checkpoint))

    def fake_classifier(**params):
        assert params["model_path"] == checkpoint
        return SimpleNamespace(get_params=lambda deep: params.copy())

    monkeypatch.setitem(
        sys.modules, "tabpfn", SimpleNamespace(TabPFNClassifier=fake_classifier),
    )
    model = create_classifier("tabpfn_v2", seed=42)
    params = model.get_params()

    assert model.name == "tabpfn_v2"
    assert params["model_path"] == checkpoint.name
    assert params["device"] == "cpu"
    assert params["random_state"] == derive_seed(42, SeedStream.MODEL)
    assert params["checkpoint_sha256"] == hashlib.sha256(b"test checkpoint").hexdigest()