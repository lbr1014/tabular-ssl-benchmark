"""Profile matching, grouped splitting and round-trip checks."""

import json
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
import pytest

from analysis.diagnostics import profile_report
from benchmark.orchestrator import run_and_save_benchmark
from config.loader import load_benchmark_config
from config.models import DatasetConfig

ROOT = Path(__file__).resolve().parents[1]


def test_profile_counts_do_not_double_count_methods_or_within_fold_matches():
    rows = pd.DataFrame({
        "fold": [1, 2], "cv_test_indices": [[0, 1, 2], [3, 4, 5]],
        "cv_test_profiles": [[0, 0, 1], [1, 2, 3]],
    }).assign(dataset_name="d", seed=1, n_train=3, n_test=3)
    report = profile_report(pd.concat([rows, rows]))
    assert report.test_rows_matching_train.tolist() == [2]
    with pytest.raises(ValueError, match="cross grouped"):
        profile_report(rows.assign(cv_group_duplicates=True))


def test_grouped_run_exports_trace_and_validates_profiles(tmp_path, mixed_dataset, monkeypatch):
    features = mixed_dataset.X.copy()
    features["feature_a"] = np.arange(len(features)) // 8
    dataset = replace(mixed_dataset, X=features, source_id=61)
    monkeypatch.setattr("benchmark.orchestrator.load_openml_dataset", lambda _: dataset)
    config = load_benchmark_config(ROOT / "configs/benchmark_cv_grouped.yaml")
    assert config.cv_group_duplicates
    with pytest.raises(ValueError, match="requires"):
        replace(config, cv_folds=None)
    config = replace(config, models=("logistic_regression",), ssl_methods=config.ssl_methods[1:2],
                     label_fractions=(0.2,), cv_folds=3, test_size=1 / 3)
    run_and_save_benchmark(datasets=(DatasetConfig(dataset.name, 61),),
                           benchmark=config, output_dir=tmp_path)
    metadata = json.loads((tmp_path / "metadata.json").read_text())
    assert len(metadata["source_sha256"]) == 64
    load = run_path(str(ROOT / "scripts/analyse_results.py"))["load_run"]
    raw = load(tmp_path)
    assert raw.experiment_id.str.endswith("__grouped").all()
    assert profile_report(raw).overlap_pct.eq(0).all()
    assert all(t["stop_reason"] for t in raw.self_training_trace)
    path = tmp_path / "results.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[0]["cv_test_profiles"][0] = records[1]["cv_test_profiles"][0]
    path.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    with pytest.raises(ValueError, match="cross grouped"):
        load(tmp_path)
