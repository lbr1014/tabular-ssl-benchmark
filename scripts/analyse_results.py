"""Verify a benchmark run and export summaries and paired comparisons."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark.experiment import ExperimentConfig
from config.matrix import generate_experiment_matrix
from config.models import BenchmarkConfig, DatasetConfig, SSLMethodConfig
from ssl_methods.factory import create_ssl_method


PAIR = ["dataset_name", "label_fraction", "seed", "test_size"]
METRICS = [
    "accuracy", "balanced_accuracy", "f1_macro", "roc_auc", "log_loss",
    "brier_score", "ece", "fit_time", "predict_time",
]


def analyse_run(run_dir: Path) -> None:
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    benchmark = config["benchmark"]
    matrix = generate_experiment_matrix(
        tuple(DatasetConfig(**dataset) for dataset in config["datasets"]),
        BenchmarkConfig(
            models=tuple(benchmark["models"]),
            ssl_methods=tuple(SSLMethodConfig(**method) for method in benchmark["ssl_methods"]),
            label_fractions=tuple(benchmark["label_fractions"]),
            seeds=tuple(benchmark["seeds"]),
            test_size=benchmark["test_size"],
        ),
    )
    with (run_dir / "results.jsonl").open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]

    expected = {}
    for spec in matrix:
        method = create_ssl_method(spec.ssl_method.name, **spec.ssl_method.params)
        experiment = ExperimentConfig(
            dataset_name=spec.dataset.name,
            model_name=spec.model_name,
            ssl_method=method.name,
            ssl_params=method.params,
            label_fraction=spec.label_fraction,
            seed=spec.seed,
            test_size=spec.test_size,
        )
        expected[experiment.experiment_id] = spec
    seen = set()
    partitions = {}
    for record in records:
        experiment_id = record["experiment_id"]
        spec = expected.get(experiment_id)
        if experiment_id in seen or spec is None:
            raise ValueError(f"Duplicate or unexpected experiment: {experiment_id}")
        seen.add(experiment_id)
        observed = (
            *(record[key] for key in PAIR), record["model_name"], record["ssl_method"],
            record["dataset_source_id"],
        )
        configured = (
            spec.dataset.name, spec.label_fraction, spec.seed, spec.test_size,
            spec.model_name, spec.ssl_method.name, spec.dataset.openml_id,
        )
        if observed != configured:
            raise ValueError(f"Result does not match configuration: {experiment_id}")
        key = observed[:len(PAIR)]
        fingerprints = record["split_sha256"]
        if set(fingerprints) != {"labeled", "unlabeled", "test"}:
            raise ValueError(f"Incomplete split fingerprints: {experiment_id}")
        if partitions.setdefault(key, fingerprints) != fingerprints:
            raise ValueError(f"Mismatched split fingerprints: {experiment_id}")

    missing = expected.keys() - seen
    if missing:
        raise ValueError(f"{len(missing)} experiments missing, including {min(missing)}")
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    if metadata["n_experiments"] != len(records):
        raise ValueError("Metadata experiment count does not match results.")

    results = pd.DataFrame.from_records(records)
    if not np.isfinite(results[METRICS].to_numpy(dtype=float)).all():
        raise ValueError("Results contain missing or non-finite metrics.")
    groups = ["dataset_name", "model_name", "label_fraction", "test_size"]
    summary = results.groupby([*groups, "ssl_method"], dropna=False)[METRICS].agg(
        ["count", "mean", "std"],
    )
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]

    pair_keys = [*PAIR, "model_name"]
    supervised = results[results["ssl_method"] == "supervised"].set_index(pair_keys)
    self_training = results[results["ssl_method"] == "self_training"].set_index(pair_keys)
    if not self_training.index.isin(supervised.index).all():
        raise ValueError("At least one Self-Training result has no supervised reference.")

    summary.to_csv(run_dir / "summary.csv")
    if not self_training.empty:
        deltas = self_training[METRICS] - supervised.loc[self_training.index, METRICS]
        deltas.add_prefix("delta_").to_csv(run_dir / "paired_deltas.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    try:
        analyse_run(args.run_dir)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Analysis failed: {exc}\n")


if __name__ == "__main__":
    main()
