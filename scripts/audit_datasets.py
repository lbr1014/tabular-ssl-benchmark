"""Verify benchmark partitions and feature transformations before training."""

import argparse
import json
from pathlib import Path

import pandas as pd

from analysis.catalogue import catalogue_figure
from analysis.figures import save_figure
from config.loader import load_benchmark_config, load_dataset_configs
from config.matrix import generate_experiment_matrix
from config.models import BenchmarkConfig, DatasetConfig
from config.serialization import serialize_benchmark_config
from datasets.audit import audit_partitions, describe_dataset
from datasets.openml_loader import load_openml_dataset


PARTITION_COLUMNS = (
    "dataset_name", "openml_id", "seed", "fold", "label_fraction",
    "n_train", "n_test", "n_labeled", "min_labeled_per_class",
    "encoded_features", "test_rows_matching_train", "tabpfn_cpu_limit_risk",
)


def audit_catalogue(
    datasets: tuple[DatasetConfig, ...], benchmark: BenchmarkConfig, output: Path
) -> int:
    """Keep failures in the report and return nonzero if any task failed."""
    matrix = generate_experiment_matrix(datasets, benchmark)
    output.mkdir(parents=True, exist_ok=True)
    config = serialize_benchmark_config(datasets=datasets, benchmark=benchmark)
    (output / "audit_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    summary, partitions = [], []
    checksums = {}
    for spec in datasets:
        if not spec.enabled:
            continue
        key = {"dataset_name": spec.name, "openml_id": spec.openml_id}
        row = dict(key, status="failed", error="")
        try:
            dataset = load_openml_dataset(spec.openml_id)
            if dataset.source_id != spec.openml_id:
                raise ValueError(f"Unexpected OpenML ID {dataset.source_id}.")
            row.update(describe_dataset(dataset))
            checksum = row["checksum"]
            if checksum:
                previous = checksums.setdefault(checksum, spec.name)
                if previous != spec.name:
                    raise ValueError(f"Source file also used by {previous}.")
            if row["target_copies"]:
                raise ValueError(f"Target recoded by {row['target_copies']}.")
            details = audit_partitions(dataset, benchmark)
            row.update(
                status="passed",
                partitions=len(details),
                min_labeled_per_class=min(d["min_labeled_per_class"] for d in details),
                max_encoded_features=max(d["encoded_features"] for d in details),
                max_test_matches=max(d["test_rows_matching_train"] for d in details),
                tabpfn_cpu_limit_risk=any(d["tabpfn_cpu_limit_risk"] for d in details),
            )
            partitions.extend({**key, **detail} for detail in details)
        except (ValueError, TypeError, OSError, RuntimeError) as exc:
            row["error"] = str(exc)
        summary.append(row)
        print(spec.name, row["status"], row["error"], flush=True)

    report = pd.DataFrame(summary)
    report.to_csv(output / "datasets.csv", index=False)
    pd.DataFrame(partitions, columns=PARTITION_COLUMNS).to_csv(output / "partitions.csv", index=False)
    fig = catalogue_figure(report)
    figure_path = output / "dataset_profiles.png"
    if fig is not None:
        save_figure(fig, figure_path, dpi=300)
    else:
        # A failed rerun must not display profiles from a previous audit.
        figure_path.unlink(missing_ok=True)
        figure_path.with_suffix(".pdf").unlink(missing_ok=True)
    failed = report.status.eq("failed").sum()
    print(f"{len(report) - failed}/{len(report)} passed, {len(partitions)} partitions, "
          f"{len(matrix)} planned experiments.")
    if "tabpfn_cpu_limit_risk" in report and report.tabpfn_cpu_limit_risk.any():
        print("Some TabPFN fits can exceed the default CPU limit of 1,000 rows. "
              "Use a GPU or review TABPFN_ALLOW_CPU_LARGE_DATASET before training.")
    return int(failed > 0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-config", type=Path, required=True)
    parser.add_argument("--benchmark-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        return audit_catalogue(
            load_dataset_configs(args.datasets_config),
            load_benchmark_config(args.benchmark_config),
            args.output_dir,
        )
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
