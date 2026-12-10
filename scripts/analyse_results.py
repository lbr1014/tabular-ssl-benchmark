"""Validate a benchmark run and report the comparisons between strategies."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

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
REPORT_METRICS = {
    "f1_macro": "mean_f1_macro",
    "auprc": "mean_auprc",
    "roc_auc": "mean_roc_auc",
    "balanced_accuracy": "mean_balanced_accuracy",
    "brier_score": "mean_brier_score",
    "ece": "mean_ece",
    "log_loss": "mean_nll",
    "ssl_coverage": "mean_ssl_coverage",
    "fit_time": "mean_fit_time_s",
    "predict_time": "mean_predict_time_s",
    "total_time_s": "mean_total_time_s",
    "peak_ram_bytes": "mean_peak_ram_bytes",
    "peak_gpu_bytes": "mean_peak_gpu_bytes",
}


def load_run(run_dir: Path) -> pd.DataFrame:
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    benchmark = config["benchmark"]
    matrix = generate_experiment_matrix(
        tuple(DatasetConfig(**dataset) for dataset in config["datasets"]),
        BenchmarkConfig(
            models=tuple(benchmark["models"]),
            ssl_methods=tuple(
                SSLMethodConfig(**method) for method in benchmark["ssl_methods"]
            ),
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
        if (
            not isinstance(fingerprints, dict)
            or set(fingerprints) != {"labeled", "unlabeled", "test"}
            or any(
                not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
                for value in fingerprints.values()
            )
        ):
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
    for metric in ("auprc", "ssl_coverage", "peak_ram_bytes", "peak_gpu_bytes"):
        if metric not in results:
            results[metric] = np.nan
    if "execution_device" not in results:
        results["execution_device"] = pd.NA
    return results


def paired_f1(results: pd.DataFrame) -> pd.DataFrame:
    """Compare SSL with a supervised reference on each split."""
    split = ["dataset_name", "seed"]
    scores = results.pivot(index=split, columns="strategy", values="f1_macro")
    deltas = {}
    supervised = results.loc[
        results["ssl_method"].eq("supervised"), "strategy"
    ].unique()
    for row in (
        results[["strategy", "ssl_method", "model_name"]].drop_duplicates().itertuples()
    ):
        baseline = f"supervised / {row.model_name}"
        if row.ssl_method == "self_training" and baseline in scores:
            deltas[row.strategy] = scores[row.strategy] - scores[baseline]
        elif row.ssl_method == "label_spreading" and len(supervised):
            deltas[row.strategy] = scores[row.strategy] - scores[supervised].max(axis=1)
    return pd.DataFrame(deltas, index=scores.index)


def summarise(
    results: pd.DataFrame, by_dataset: pd.DataFrame, deltas: pd.DataFrame
) -> pd.DataFrame:
    f1 = by_dataset["f1_macro"].unstack()
    summary = (
        by_dataset[list(REPORT_METRICS)]
        .groupby(level="strategy")
        .mean()
        .rename(columns=REPORT_METRICS)
    )
    summary["median_total_time_s"] = (
        by_dataset["total_time_s"].groupby(level="strategy").median()
    )
    summary["mean_f1_rank"] = (
        f1.round(F1_RANK_DECIMALS).rank(axis=1, ascending=False).mean()
    )
    rounded = f1.round(F1_RANK_DECIMALS)
    summary["datasets_best_f1"] = rounded.eq(rounded.max(axis=1), axis=0).sum()
    summary["datasets"] = len(f1)
    summary["seeds_per_dataset"] = results["seed"].nunique()
    summary["execution_device"] = results.groupby("strategy")[
        "execution_device"
    ].first()
    if not deltas.empty:
        by_dataset_delta = deltas.groupby(level="dataset_name")
        means = by_dataset_delta.mean()
        summary["ssl_reference"] = [
            {
                "self_training": "same supervised classifier",
                "label_spreading": "best supervised score per split",
            }.get(name.split(" / ")[0])
            for name in summary.index
        ]
        summary.loc[~summary.index.isin(means.columns), "ssl_reference"] = None
        summary["mean_f1_delta_vs_supervised"] = means.mean()
        summary["mean_within_dataset_delta_std"] = by_dataset_delta.std().mean()
        summary["datasets_improved"] = (means > TIE_TOLERANCE).sum()
        summary["datasets_tied"] = (means.abs() <= TIE_TOLERANCE).sum()
        summary["datasets_worsened"] = (means < -TIE_TOLERANCE).sum()
    return summary.sort_values(
        ["mean_f1_rank", "mean_f1_macro"], ascending=[True, False]
    )


def paired_f1_figure(dataset_deltas, fraction, test_size, path, dpi):
    changes = dataset_deltas * 100
    fig = Figure(
        figsize=(2.0 + 2.8 * len(changes.columns), max(3.6, 0.28 * len(changes) + 2.2)),
        layout="constrained",
    )
    FigureCanvasAgg(fig)
    axes = fig.subplots(
        1, len(changes.columns), sharex=True, sharey=True, squeeze=False
    )
    positions = np.arange(len(changes))
    mean_position = len(changes) + 0.35
    limit = max(changes.abs().max().max() * 1.12, 0.1)
    for ax, (strategy, values) in zip(axes[0], changes.items()):
        method, _, model = strategy.partition(" / ")
        reference = (
            f"Supervised {model.replace('_', ' ')}"
            if model
            else ("Best supervised score per split")
        )
        title = (
            f"{method.replace('_', ' ')} / {model.replace('_', ' ')}"
            if model
            else (method.replace("_", " "))
        )
        ax.set_title(f"{title}\nvs. {reference}", fontsize=9)
        ax.axvline(0, color="#525D68", linewidth=1)
        ax.axhline(len(changes) - 0.25, color="#CBD2D9", linewidth=0.8)
        ax.scatter(values, positions, color="#285F91", zorder=3)
        ax.scatter(values.mean(), mean_position, marker="D", color="#AD4E13", zorder=3)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
    axes[0, 0].set_yticks([*positions, mean_position], [*changes.index, "Mean"])
    axes[0, 0].set(xlim=(-limit, limit), ylim=(mean_position + 0.6, -0.6))
    fig.suptitle(
        "Macro F1 change versus supervised reference\n"
        f"{fraction:.2%} labeled training data · {test_size:.2%} test split"
    )
    fig.supxlabel("Change in macro F1 (percentage points)")
    fig.savefig(path, dpi=dpi)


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
    fig.suptitle(
        f"{fraction * 100:g}% labeled training data · {test_size * 100:g}% test split"
    )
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
        ax.set_title("SSL vs. supervised")
        for row, values in enumerate(deltas.to_numpy() * 100):
            for col, value in enumerate(values):
                color = "white" if abs(value) > 0.62 * limit else "#243447"
                ax.text(
                    col, row, f"{value:+.2f}", ha="center", va="center", color=color
                )
        fig.colorbar(heat, ax=ax, label="Macro F1 change (percentage points)")
    fig.savefig(path, dpi=dpi)


def label_curve(summary, aulc, test_size, path, dpi):
    fig = Figure(figsize=(8, 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for strategy, rows in summary.groupby("strategy"):
        ax.plot(
            rows["label_fraction"],
            rows["mean_f1_macro"],
            marker="o",
            label=f"{strategy.replace('_', ' ')} ({aulc.loc[strategy, 'aulc_f1']:.3f})",
        )
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set(
        title=f"Label efficiency · {test_size:.0%} test split",
        xlabel="Labeled share of training data",
        ylabel="Mean macro F1",
    )
    ax.grid(alpha=0.25)
    ax.legend(
        loc="upper left", bbox_to_anchor=(1, 1), frameon=False, title="Strategy (AULC)"
    )
    fig.savefig(path, dpi=dpi)


def analyse_run(run_dir: Path, output: Path | None = None, dpi: int = 160) -> None:
    results = load_run(run_dir)
    output = output if output is not None else run_dir
    output.mkdir(parents=True, exist_ok=True)
    summaries = []
    dataset_reports = []
    for (fraction, test_size), group in results.groupby(SETTINGS):
        deltas = paired_f1(group)
        metadata = [
            column
            for column in ("n_train", "n_classes", "minority_class_share")
            if column in group
        ]
        by_dataset = group.groupby(["dataset_name", "strategy"])[
            [*REPORT_METRICS, *metadata]
        ].mean()
        summary = summarise(group, by_dataset, deltas)
        dataset_deltas = deltas.groupby(level="dataset_name").mean()
        if not dataset_deltas.empty:
            paired_f1_figure(
                dataset_deltas,
                fraction,
                test_size,
                output / f"paired_f1_labels_{fraction}_test_{test_size}.png",
                dpi,
            )
        if len(summary) > 1:
            path = output / f"comparison_labels_{fraction}_test_{test_size}.png"
            comparison_figure(summary, dataset_deltas, fraction, test_size, path, dpi)
            details = by_dataset[["f1_macro", *metadata]].copy()
            scores = details["f1_macro"].round(F1_RANK_DECIMALS)
            details["f1_rank"] = scores.groupby(level="dataset_name").rank(
                method="min",
                ascending=False,
            )
            details["f1_gap_to_best"] = (
                scores.groupby(level="dataset_name").transform("max") - scores
            )
            details["f1_delta_vs_supervised"] = (
                dataset_deltas.rename_axis(columns="strategy").stack()
                if not dataset_deltas.empty
                else np.nan
            )
            dataset_reports.append(
                details.reset_index().assign(
                    label_fraction=fraction, test_size=test_size
                )
            )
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
    if dataset_reports:
        pd.concat(dataset_reports, ignore_index=True).to_csv(
            output / "dataset_comparison.csv",
            index=False,
        )
    curve_summaries = []
    for test_size, group in comparison.groupby("test_size"):
        if group["label_fraction"].nunique() > 1:
            scores = group.pivot(
                index="label_fraction", columns="strategy", values="mean_f1_macro"
            )
            budgets = scores.index.to_numpy()
            widths = np.diff(budgets)
            rows = scores.to_numpy()
            area = ((rows[:-1] + rows[1:]) / 2 * widths[:, None]).sum(axis=0)
            aulc = pd.DataFrame({"aulc_f1": area / widths.sum()}, index=scores.columns)
            curve_summaries.append(
                aulc.reset_index().assign(
                    test_size=test_size,
                    min_label_fraction=budgets[0],
                    max_label_fraction=budgets[-1],
                )
            )
            label_curve(
                group,
                aulc,
                test_size,
                output / f"label_curve_test_{test_size}.png",
                dpi,
            )
    if curve_summaries:
        pd.concat(curve_summaries, ignore_index=True).to_csv(
            output / "learning_curve_auc.csv", index=False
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
