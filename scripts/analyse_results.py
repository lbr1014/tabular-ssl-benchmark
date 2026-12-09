"""Validate a benchmark run and report the comparisons between strategies."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from benchmark.experiment import ExperimentConfig
from config.matrix import generate_experiment_matrix
from config.models import BenchmarkConfig, DatasetConfig, SSLMethodConfig
from ssl_methods.factory import create_ssl_method


PAIR = ["dataset_name", "label_fraction", "seed", "test_size"]
SETTINGS = ["label_fraction", "test_size"]
METRICS = [
    "accuracy",
    "balanced_accuracy",
    "f1_macro",
    "roc_auc",
    "log_loss",
    "brier_score",
    "ece",
    "fit_time",
    "predict_time",
]
F1_RANK_DECIMALS = 10
TIE_TOLERANCE = 1e-10


def load_run(run_dir: Path) -> pd.DataFrame:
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
            *(record[key] for key in PAIR),
            record["model_name"],
            record["ssl_method"],
            record["dataset_source_id"],
        )
        configured = (
            spec.dataset.name,
            spec.label_fraction,
            spec.seed,
            spec.test_size,
            spec.model_name,
            spec.ssl_method.name,
            spec.dataset.openml_id,
        )
        if observed != configured:
            raise ValueError(f"Result does not match configuration: {experiment_id}")
        key = observed[: len(PAIR)]
        fingerprints = record.get("split_sha256")
        if not isinstance(fingerprints, dict) or set(fingerprints) != {
            "labeled",
            "unlabeled",
            "test",
        }:
            raise ValueError(f"Incomplete split fingerprints: {experiment_id}")
        partition = (fingerprints, record.get("dataset_checksum"))
        if partitions.setdefault(key, partition) != partition:
            raise ValueError(f"Mismatched dataset or split: {experiment_id}")

    missing = expected.keys() - seen
    if missing:
        raise ValueError(
            f"{len(missing)} experiments missing, including {min(missing)}"
        )
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    if metadata["n_experiments"] != len(records):
        raise ValueError("Metadata experiment count does not match results.")

    results = pd.DataFrame.from_records(records)
    if not np.isfinite(results[METRICS].to_numpy(dtype=float)).all():
        raise ValueError("Results contain missing or non-finite metrics.")
    results["strategy"] = results["ssl_method"] + results["model_name"].map(
        lambda model: f" / {model}" if model else ""
    )
    results["total_time_s"] = results["fit_time"] + results["predict_time"]
    return results


def paired_f1(results: pd.DataFrame) -> pd.DataFrame:
    """Compare Self-Training with its supervised model on the same split."""
    split = ["dataset_name", "seed"]
    scores = results.pivot(index=split, columns="strategy", values="f1_macro")
    deltas = {}
    for row in (
        results[["strategy", "ssl_method", "model_name"]].drop_duplicates().itertuples()
    ):
        baseline = f"supervised / {row.model_name}"
        if row.ssl_method == "self_training" and baseline in scores:
            deltas[row.strategy] = scores[row.strategy] - scores[baseline]
    return pd.DataFrame(deltas, index=scores.index).groupby(level="dataset_name").mean()


def summarise(results: pd.DataFrame, deltas: pd.DataFrame) -> pd.DataFrame:
    by_dataset = results.groupby(["dataset_name", "strategy"])[
        ["f1_macro", "balanced_accuracy", "log_loss", "total_time_s"]
    ].mean()
    f1 = by_dataset["f1_macro"].unstack()
    summary = by_dataset.groupby(level="strategy").mean().add_prefix("mean_")
    summary["median_total_time_s"] = (
        by_dataset["total_time_s"].groupby(level="strategy").median()
    )
    summary["mean_f1_rank"] = (
        f1.round(F1_RANK_DECIMALS).rank(axis=1, ascending=False).mean()
    )
    summary["datasets"] = len(f1)
    summary["seeds_per_dataset"] = results["seed"].nunique()
    if not deltas.empty:
        summary["mean_f1_delta_vs_supervised"] = deltas.mean()
        summary["datasets_improved"] = (deltas > TIE_TOLERANCE).sum()
        summary["datasets_tied"] = (deltas.abs() <= TIE_TOLERANCE).sum()
        summary["datasets_worsened"] = (deltas < -TIE_TOLERANCE).sum()
    return summary.sort_values(
        ["mean_f1_rank", "mean_f1_macro"], ascending=[True, False]
    )


def comparison_figure(summary, deltas, fraction, test_size, path, dpi):
    fig = Figure(
        figsize=(12, max(4.5, 0.45 * len(summary) + 2.2)), layout="constrained"
    )
    FigureCanvasAgg(fig)
    axes = fig.subplots(
        1,
        3 if not deltas.empty else 2,
        gridspec_kw={
            "width_ratios": [1, 1, 1.65] if not deltas.empty else [1, 1],
        },
    )
    fig.suptitle(f"{fraction:.0%} labeled training data · {test_size:.0%} test split")
    ranks, cost = axes[:2]
    ranks.plot(summary["mean_f1_rank"], range(len(summary)), "o", color="#285F91")
    ranks.invert_yaxis()
    ranks.set_xlim(0.75, len(summary) + 0.25)
    ranks.set_title("Macro F1 ranking")
    ranks.set_xlabel("Mean dataset rank (1 = best)")
    ranks.grid(axis="x", alpha=0.25)

    times = summary["mean_total_time_s"]
    cost.scatter(
        times,
        summary["mean_f1_macro"],
        c=summary["mean_f1_rank"],
        cmap="viridis_r",
        edgecolors="#243447",
        vmin=1,
        vmax=len(summary),
    )
    for position, (time, f1) in enumerate(
        zip(times, summary["mean_f1_macro"]), start=1
    ):
        cost.annotate(
            str(position), (time, f1), xytext=(5, 4), textcoords="offset points"
        )
    ranks.set_yticks(
        range(len(summary)),
        [f"{i}. {label.replace('_', ' ')}" for i, label in enumerate(summary.index, 1)],
    )
    if times.gt(0).all():
        cost.set_xscale("log")
    cost.set_title("Performance vs. cost")
    cost.set(xlabel="Mean fit + predict time (s)", ylabel="Mean macro F1")
    cost.grid(alpha=0.25)

    if not deltas.empty:
        ax = axes[2]
        limit = max(deltas.abs().to_numpy().max() * 100, 0.01)
        heat = ax.imshow(
            deltas * 100, cmap="BrBG", vmin=-limit, vmax=limit, aspect="auto"
        )
        ax.set_yticks(range(len(deltas)), deltas.index)
        ax.set_xticks(
            range(len(deltas.columns)),
            [column.split(" / ")[-1].replace("_", " ") for column in deltas],
            rotation=25,
            ha="right",
        )
        ax.set_title("Self-Training vs. supervised")
        for row, values in enumerate(deltas.to_numpy() * 100):
            for col, value in enumerate(values):
                color = "white" if abs(value) > 0.62 * limit else "#243447"
                ax.text(
                    col, row, f"{value:+.2f}", ha="center", va="center", color=color
                )
        fig.colorbar(heat, ax=ax, label="Macro F1 change (percentage points)")
    fig.savefig(path, dpi=dpi)


def label_curve(summary, test_size, path, dpi):
    fig = Figure(figsize=(8, 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for strategy, rows in summary.groupby("strategy"):
        ax.plot(
            rows["label_fraction"],
            rows["mean_f1_macro"],
            marker="o",
            label=strategy.replace("_", " "),
        )
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set(
        title=f"Label efficiency · {test_size:.0%} test split",
        xlabel="Labeled share of training data",
        ylabel="Mean macro F1",
    )
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    fig.savefig(path, dpi=dpi)


def analyse_run(run_dir: Path, output: Path | None = None, dpi: int = 160) -> None:
    results = load_run(run_dir)
    output = output if output is not None else run_dir
    output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for (fraction, test_size), group in results.groupby(SETTINGS):
        deltas = paired_f1(group)
        summary = summarise(group, deltas)
        if len(summary) > 1:
            path = output / f"comparison_labels_{fraction}_test_{test_size}.png"
            comparison_figure(summary, deltas, fraction, test_size, path, dpi)
        summaries.append(
            summary.reset_index().assign(label_fraction=fraction, test_size=test_size)
        )

    comparison = pd.concat(summaries, ignore_index=True)
    first = [
        *SETTINGS,
        "strategy",
        "mean_f1_rank",
        "mean_f1_macro",
        "datasets",
        "seeds_per_dataset",
    ]
    comparison[[*first, *comparison.columns.drop(first)]].to_csv(
        output / "comparison.csv",
        index=False,
    )
    for test_size, group in comparison.groupby("test_size"):
        if group["label_fraction"].nunique() > 1:
            label_curve(
                group, test_size, output / f"label_curve_test_{test_size}.png", dpi
            )


def main(default_output: Path | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=default_output,
        help=f"Defaults to {default_output or 'the run directory'}",
    )
    parser.add_argument("--dpi", type=int, default=160)
    args = parser.parse_args()
    try:
        analyse_run(args.run_dir, args.output, args.dpi)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Analysis failed: {exc}\n")


if __name__ == "__main__":
    main()
