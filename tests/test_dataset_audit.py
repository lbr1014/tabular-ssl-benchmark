"""Exercise the audit on synthetic data without network or model dependencies."""

import json
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
import pytest

from config.loader import load_benchmark_config, load_dataset_configs
from config.matrix import generate_experiment_matrix
from config.models import DatasetConfig
from datasets.audit import audit_partitions, describe_dataset

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def protocol():
    return load_benchmark_config(ROOT / "configs/benchmark_cv_grouped.yaml")


def test_catalogue_keeps_pilot_and_defines_distinct_tasks(protocol):
    original = load_dataset_configs(ROOT / "configs/datasets.yaml")
    expanded = load_dataset_configs(ROOT / "configs/datasets_expanded.yaml")
    assert expanded[:len(original)] == original
    assert len({d.openml_id for d in expanded if d.enabled}) == 20
    assert len(generate_experiment_matrix(expanded, protocol)) == 3500


def test_profiles_and_target_recoding(mixed_dataset):
    x = mixed_dataset.X.copy()
    x.loc[1] = x.loc[0]
    x.loc[2, "feature_a"] = np.nan
    summary = describe_dataset(replace(mixed_dataset, X=x))
    assert summary["duplicate_rows"] == summary["conflicting_profiles"] == 1
    assert summary["missing_pct"] == pytest.approx(100 / 300)
    assert not summary["target_copies"]
    assert describe_dataset(mixed_dataset)["target_copies"] == "category"


def test_audit_uses_only_labeled_categories_and_checks_all_budgets(mixed_dataset, protocol):
    x = mixed_dataset.X.copy()
    x["category"] = [f"row{i}" for i in range(len(x))]
    rows = audit_partitions(replace(mixed_dataset, X=x), protocol)
    assert len(rows) == 25
    for row in rows:
        assert row["encoded_features"] == 2 + row["n_labeled"]
        assert row["min_labeled_per_class"] >= 1
        assert row["test_rows_matching_train"] == 0


def test_tabpfn_screen_is_conditional_on_models_and_checks_encoded_width(mixed_dataset, protocol):
    x = pd.concat([mixed_dataset.X] * 8, ignore_index=True)
    x["category"] = [f"row{i}" for i in range(len(x))]
    y = pd.concat([mixed_dataset.y] * 8, ignore_index=True)
    dataset = replace(mixed_dataset, X=x, y=y)
    config = replace(protocol, label_fractions=(1.0,))
    with pytest.raises(ValueError, match="encoded features"):
        audit_partitions(dataset, config)
    assert len(audit_partitions(dataset, replace(config, models=("random_forest",)))) == 5
    with pytest.raises(ValueError, match="10 classes"):
        audit_partitions(replace(dataset, y=y.index.to_series() % 11), config)


def test_cli_reports_all_grouped_folds_and_budgets(tmp_path, mixed_dataset, monkeypatch):
    main = run_path(str(ROOT / "scripts/audit_datasets.py"))["main"]
    catalogue = tmp_path / "datasets.yaml"
    catalogue.write_text("datasets: [{name: synthetic, openml_id: 1}]", encoding="utf-8")
    output = tmp_path / "audit"
    monkeypatch.setattr(sys, "argv", [
        "audit_datasets.py", "--datasets-config", str(catalogue),
        "--benchmark-config", str(ROOT / "configs/benchmark_cv_grouped.yaml"),
        "--output-dir", str(output),
    ])
    # Repeat every profile so splitting individual rows would leak across folds.
    x = mixed_dataset.X.assign(category="constant")
    dataset = replace(
        mixed_dataset, source_id=1,
        X=pd.concat([x, x], ignore_index=True),
        y=pd.concat([mixed_dataset.y, mixed_dataset.y], ignore_index=True),
    )
    monkeypatch.setitem(main.__globals__, "load_openml_dataset", lambda source_id: dataset)
    assert main() == 0
    config = json.loads((output / "audit_config.json").read_text(encoding="utf-8"))["benchmark"]
    assert config["cv_group_duplicates"] is True
    partitions = pd.read_csv(output / "partitions.csv")
    expected = product(config["seeds"], range(1, config["cv_folds"] + 1), config["label_fractions"])
    keys = partitions[["seed", "fold", "label_fraction"]]
    assert sorted(keys.itertuples(index=False, name=None)) == sorted(expected)
    assert partitions.test_rows_matching_train.eq(0).all()
    full = partitions.loc[partitions.label_fraction.eq(1.0)]
    assert full.n_labeled.eq(full.n_train).all()


def test_reports_keep_failures_and_skip_disabled_tasks(tmp_path, mixed_dataset, protocol, monkeypatch):
    audit = run_path(str(ROOT / "scripts/audit_datasets.py"))["audit_catalogue"]
    loaded = []

    def load(source_id):
        loaded.append(source_id)
        if source_id == 1:
            raise OSError("not available")
        if source_id == 2:
            return replace(mixed_dataset, source_id=source_id)
        x = mixed_dataset.X.copy()
        x["category"] = "value"
        return replace(mixed_dataset, X=x, source_id=source_id,
                       metadata={"openml_details": {"md5_checksum": "same"}})

    monkeypatch.setitem(audit.__globals__, "load_openml_dataset", load)
    configs = tuple(DatasetConfig(str(i), i, enabled=i != 5) for i in range(1, 6))
    assert audit(configs, protocol, tmp_path) == 1
    assert loaded == [1, 2, 3, 4]
    summary = pd.read_csv(tmp_path / "datasets.csv")
    assert summary.status.tolist() == ["failed", "failed", "passed", "failed"]
    assert "Target recoded" in summary.error.iloc[1]
    assert "also used" in summary.error.iloc[3]
    assert len(pd.read_csv(tmp_path / "partitions.csv")) == 25
    assert (tmp_path / "dataset_profiles.png").read_bytes().startswith(b"\x89PNG")
    assert (tmp_path / "dataset_profiles.pdf").read_bytes().startswith(b"%PDF")


def test_failed_rerun_clears_previous_figures_and_keeps_csv_headers(tmp_path, protocol, monkeypatch):
    audit = run_path(str(ROOT / "scripts/audit_datasets.py"))["audit_catalogue"]

    def unavailable(source_id):
        raise OSError("not available")

    monkeypatch.setitem(audit.__globals__, "load_openml_dataset", unavailable)
    for extension in ("png", "pdf"):
        (tmp_path / f"dataset_profiles.{extension}").write_bytes(b"old figure")
    assert audit((DatasetConfig("offline", 1),), protocol, tmp_path) == 1
    assert pd.read_csv(tmp_path / "datasets.csv").status.tolist() == ["failed"]
    partitions = pd.read_csv(tmp_path / "partitions.csv")
    assert partitions.empty
    assert {"dataset_name", "seed", "fold", "label_fraction"} <= set(partitions.columns)
    assert not list(tmp_path.glob("dataset_profiles.*"))
