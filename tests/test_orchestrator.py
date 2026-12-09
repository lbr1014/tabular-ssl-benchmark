"""Orchestration tests for benchmark execution.
This module tests the orchestration of benchmark execution,
including dataset loading, experiment generation, and result collection."""

import json

from unittest.mock import patch
import pytest

from benchmark.orchestrator import _load_enabled_datasets, run_and_save_benchmark, run_benchmark
from config.models import BenchmarkConfig, DatasetConfig, SSLMethodConfig


def test_load_enabled_datasets_skips_disabled_datasets(
    monkeypatch,
    mixed_dataset,
):
    """Disabled datasets should not be loaded."""
    requested_ids = []

    def fake_loader(data_id):
        requested_ids.append(data_id)
        return mixed_dataset

    monkeypatch.setattr(
        "benchmark.orchestrator.load_openml_dataset",
        fake_loader,
    )

    configs = (
        DatasetConfig(
            name="local_alias",
            openml_id=61,
            enabled=True,
        ),
        DatasetConfig(
            name="disabled_dataset",
            openml_id=999,
            enabled=False,
        ),
    )

    loaded = _load_enabled_datasets(configs)

    assert requested_ids == [61]
    assert set(loaded) == {"local_alias"}
    assert loaded["local_alias"].name == "local_alias"
    assert loaded["local_alias"].X is mixed_dataset.X

def test_run_benchmark_executes_complete_matrix(
    monkeypatch,
    mixed_dataset,
):
    """A benchmark should execute every generated experiment."""
    monkeypatch.setattr(
        "benchmark.orchestrator.load_openml_dataset",
        lambda data_id: mixed_dataset,
    )

    datasets = (
        DatasetConfig(
            name=mixed_dataset.name,
            openml_id=61,
            enabled=True,
        ),
    )

    benchmark = BenchmarkConfig(
        models=(
            "logistic_regression",
            "random_forest",
        ),
        ssl_methods=(SSLMethodConfig(name="supervised"),),
        label_fractions=(
            0.5,
            1.0,
        ),
        seeds=(
            1,
            2,
        ),
        test_size=0.2,
    )

    results = run_benchmark(
        datasets=datasets,
        benchmark=benchmark,
    )

    expected_count = (
        len(benchmark.models)
        * len(benchmark.ssl_methods)
        * len(benchmark.label_fractions)
        * len(benchmark.seeds)
    )

    assert len(results) == expected_count

    actual_combinations = {
        (
            result.config.model_name,
            result.config.ssl_method,
            result.config.label_fraction,
            result.config.seed,
        )
        for result in results
    }

    expected_combinations = {
        (
            model_name,
            ssl_method.name,
            label_fraction,
            seed,
        )
        for model_name in benchmark.models
        for ssl_method in benchmark.ssl_methods
        for label_fraction in benchmark.label_fractions
        for seed in benchmark.seeds
    }

    assert actual_combinations == expected_combinations

def test_run_benchmark_loads_each_dataset_once(
    monkeypatch,
    mixed_dataset,
):
    """A dataset should be loaded once regardless of experiment count."""
    requested_ids = []

    def fake_loader(data_id):
        requested_ids.append(data_id)
        return mixed_dataset

    monkeypatch.setattr(
        "benchmark.orchestrator.load_openml_dataset",
        fake_loader,
    )

    datasets = (
        DatasetConfig(
            name=mixed_dataset.name,
            openml_id=61,
            enabled=True,
        ),
    )

    benchmark = BenchmarkConfig(
        models=(
            "logistic_regression",
            "random_forest",
        ),
        ssl_methods=(SSLMethodConfig(name="supervised"),),
        label_fractions=(
            0.1,
            0.5,
            1.0,
        ),
        seeds=(
            1,
            2,
            3,
        ),
        test_size=0.2,
    )

    results = run_benchmark(
        datasets=datasets,
        benchmark=benchmark,
    )

    assert len(results) == 18
    assert requested_ids == [61]

def test_run_benchmark_is_reproducible(
    monkeypatch,
    mixed_dataset,
):
    """Equal benchmark configurations should reproduce metric results."""
    monkeypatch.setattr(
        "benchmark.orchestrator.load_openml_dataset",
        lambda data_id: mixed_dataset,
    )

    datasets = (
        DatasetConfig(
            name=mixed_dataset.name,
            openml_id=61,
        ),
    )

    benchmark = BenchmarkConfig(
        models=("random_forest",),
        ssl_methods=(
            SSLMethodConfig(name="supervised"),
            SSLMethodConfig(name="label_spreading", requires_base_model=False),
        ),
        label_fractions=(0.5,),
        seeds=(42,),
        test_size=0.2,
    )

    first = run_benchmark(
        datasets=datasets,
        benchmark=benchmark,
    )

    second = run_benchmark(
        datasets=datasets,
        benchmark=benchmark,
    )

    assert len(first) == len(second) == 2
    assert first[0].metadata["split_sha256"] == first[1].metadata["split_sha256"]

    for first_result, second_result in zip(
        first,
        second,
        strict=True,
    ):
        assert first_result.config == second_result.config
        assert first_result.metrics == second_result.metrics
        resource_fields = {"peak_ram_bytes", "peak_gpu_bytes"}
        assert {
            key: value for key, value in first_result.metadata.items()
            if key not in resource_fields
        } == {
            key: value for key, value in second_result.metadata.items()
            if key not in resource_fields
        }

def test_run_and_save_benchmark_persists_complete_run(
    monkeypatch,
    mixed_dataset,
    tmp_path,
):
    """A complete benchmark run should persist all reproducibility artifacts."""
    monkeypatch.setattr(
        "benchmark.orchestrator.load_openml_dataset",
        lambda data_id: mixed_dataset,
    )

    datasets = (
        DatasetConfig(
            name=mixed_dataset.name,
            openml_id=61,
            enabled=True,
        ),
    )

    benchmark = BenchmarkConfig(
        models=("logistic_regression",),
        ssl_methods=(SSLMethodConfig(name="supervised"),),
        label_fractions=(0.5,),
        seeds=(42,),
        test_size=0.2,
    )

    artifacts = run_and_save_benchmark(
        datasets=datasets,
        benchmark=benchmark,
        output_dir=tmp_path,
    )

    assert artifacts.results_jsonl.exists()
    assert artifacts.results_csv.exists()
    assert artifacts.metadata_json.exists()
    assert artifacts.config_json.exists()

    with artifacts.metadata_json.open(
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    assert metadata["n_experiments"] == 1

    with artifacts.config_json.open(
        "r",
        encoding="utf-8",
    ) as file:
        stored_config = json.load(file)

    assert stored_config["benchmark"]["test_size"] == 0.2
    assert stored_config["benchmark"]["seeds"] == [42]
    assert stored_config["benchmark"]["models"] == [
        "logistic_regression"
    ]
    assert stored_config["benchmark"]["ssl_methods"] == [
        {
            "name": "supervised",
            "requires_base_model": True,
            "params": {},
        }
    ]

    with artifacts.results_jsonl.open(
        "r",
        encoding="utf-8",
    ) as file:
        records = [
            json.loads(line)
            for line in file
        ]

    assert len(records) == 1
    assert records[0]["model_name"] == "logistic_regression"
    assert records[0]["ssl_method"] == "supervised"
    assert records[0]["seed"] == 42
    assert records[0]["label_fraction"] == 0.5
    assert records[0]["test_size"] == 0.2

def make_benchmark(
    *,
    model_name="logistic_regression",
    method_name="supervised",
):
    """Create a minimal benchmark configuration."""
    return BenchmarkConfig(
        models=(model_name,),
        ssl_methods=(
            SSLMethodConfig(name=method_name),
        ),
        label_fractions=(0.1,),
        seeds=(42,),
        test_size=0.2,
    )


def make_datasets():
    """Create a dataset configuration without downloading it."""
    return (
        DatasetConfig(
            name="iris",
            openml_id=61,
            enabled=True,
        ),
    )


def test_unknown_model_fails_before_dataset_loading():
    """Invalid models must not trigger OpenML downloads."""
    benchmark = make_benchmark(model_name="unknown_model")

    with patch(
        "benchmark.orchestrator._load_enabled_datasets"
    ) as mock_load:
        with pytest.raises(ValueError, match="Invalid benchmark model"):
            run_benchmark(
                datasets=make_datasets(),
                benchmark=benchmark,
            )

    mock_load.assert_not_called()


def test_unknown_ssl_method_fails_before_dataset_loading():
    """Invalid SSL methods must not trigger OpenML downloads."""
    benchmark = make_benchmark(method_name="unknown_method")

    with patch(
        "benchmark.orchestrator._load_enabled_datasets"
    ) as mock_load:
        with pytest.raises(ValueError, match="Invalid SSL method"):
            run_benchmark(
                datasets=make_datasets(),
                benchmark=benchmark,
            )

    mock_load.assert_not_called()


def test_disabled_datasets_fail_before_dataset_loading():
    """A benchmark with no enabled datasets must fail early."""
    benchmark = make_benchmark()

    datasets = (
        DatasetConfig(
            name="iris",
            openml_id=61,
            enabled=False,
        ),
    )

    with patch(
        "benchmark.orchestrator._load_enabled_datasets"
    ) as mock_load:
        with pytest.raises(
            ValueError,
            match="At least one dataset must be enabled",
        ):
            run_benchmark(
                datasets=datasets,
                benchmark=benchmark,
            )

    mock_load.assert_not_called()
