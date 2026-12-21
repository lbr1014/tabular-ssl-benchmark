"""Validate a benchmark run and report the comparisons between strategies."""

import argparse
import json
import re
from itertools import cycle
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, PercentFormatter

from analysis.comparisons import PAIR, TIE_TOLERANCE, add_tabpfn_reference, pairwise_f1
from analysis.statistics import friedman_test
from analysis.validation import validate_run_metadata
from benchmark.experiment import ExperimentConfig
from config.matrix import generate_experiment_matrix
from config.models import BenchmarkConfig, DatasetConfig, SSLMethodConfig
from ssl_methods.factory import create_ssl_method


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
        expected[experiment.experiment_id] = (spec, experiment.ssl_params)
    seen = set()
    partitions = {}
    test_partitions = {}
    for record in records:
        experiment_id = record["experiment_id"]
        if experiment_id in seen or experiment_id not in expected:
            raise ValueError(f"Duplicate or unexpected experiment: {experiment_id}")
        spec, expected_params = expected[experiment_id]
        if record.get("ssl_params") != expected_params:
            raise ValueError(f"Mismatched SSL parameters: {experiment_id}")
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
        test_key = (spec.dataset.name, spec.seed, spec.test_size)
        test_partition = (fingerprints["test"], record.get("dataset_checksum"))
        if test_partitions.setdefault(test_key, test_partition) != test_partition:
            raise ValueError(f"Mismatched test or dataset across fractions: {experiment_id}")

    missing = expected.keys() - seen
    if missing:
        raise ValueError(
            f"{len(missing)} experiments missing, including {min(missing)}"
        )
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    if metadata["n_experiments"] != len(records):
        raise ValueError("Metadata experiment count does not match results.")

    validate_run_metadata(records)
    results = pd.DataFrame.from_records(records)
    if not np.isfinite(results[METRICS].to_numpy(dtype=float)).all():
        raise ValueError("Results contain missing or non-finite metrics.")
    results["strategy"] = results["ssl_method"] + results["model_name"].fillna("").map(
        lambda model: f" / {model}" if model else ""
    )
    results["total_time_s"] = results["fit_time"] + results["predict_time"]
    results = add_full_label_reference(results)
    for metric in ("auprc", "ssl_coverage", "peak_ram_bytes", "peak_gpu_bytes"):
        if metric not in results:
            results[metric] = np.nan
    if "execution_device" not in results:
        results["execution_device"] = pd.NA
    return results


def add_full_label_reference(results: pd.DataFrame) -> pd.DataFrame:
    """Pair each score with the fully labeled classifier on the same test set."""
    results = results.copy()
    results["full_label_reference"] = results["strategy"].str.replace(
        r"^self_training / ", "supervised / ", regex=True
    )
    keys = ["dataset_name", "seed", "test_size", "full_label_reference"]
    reference = results.loc[
        results["label_fraction"].eq(1) & ~results["ssl_method"].eq("self_training"),
        [*keys, "f1_macro"],
    ].rename(columns={"f1_macro": "full_label_f1"})
    results = results.merge(reference, how="left", on=keys, validate="many_to_one")
    results.loc[results["full_label_f1"].isna(), "full_label_reference"] = pd.NA
    results["f1_delta_vs_full"] = results["f1_macro"] - results["full_label_f1"]
    return results


def paired_f1(results: pd.DataFrame) -> pd.DataFrame:
    """Compare Self-Training with its supervised classifier at the same budget."""
    split = ["dataset_name", "seed"]
    scores = results.pivot(index=split, columns="strategy", values="f1_macro")
    deltas = {}
    for row in (
        results[["strategy", "ssl_method", "model_name"]].drop_duplicates().itertuples()
    ):
        baseline = f"supervised / {row.model_name}"
        if row.ssl_method == "self_training" and baseline in scores:
            deltas[row.strategy] = scores[row.strategy] - scores[baseline]
    return pd.DataFrame(deltas, index=scores.index)


def ranked_scores(group: pd.DataFrame, by_dataset: pd.DataFrame) -> pd.Series:
    """Keep one entry per classifier when no unlabeled rows remain."""
    scores = by_dataset["f1_macro"].round(F1_RANK_DECIMALS)
    if group["label_fraction"].eq(1).all():
        supervised = group.loc[group["ssl_method"].eq("supervised"), "model_name"]
        duplicate = group["ssl_method"].eq("self_training") & group["model_name"].isin(supervised)
        excluded = group.loc[duplicate, "strategy"]
        scores = scores[~scores.index.get_level_values("strategy").isin(excluded)]
    return scores


def execution_devices(devices: pd.Series) -> str | None:
    """Keep CPU fallbacks visible when combining runs across seeds and datasets."""
    names = sorted(devices.dropna().unique())
    return ", ".join(names) or None


def summarise(
    results: pd.DataFrame, by_dataset: pd.DataFrame, deltas: pd.DataFrame
) -> pd.DataFrame:
    f1 = by_dataset["ranked_score"].dropna().unstack()
    summary = (
        by_dataset[list(REPORT_METRICS)]
        .groupby(level="strategy")
        .mean()
        .rename(columns=REPORT_METRICS)
    )
    summary["median_total_time_s"] = (
        by_dataset["total_time_s"].groupby(level="strategy").median()
    )
    summary["mean_f1_rank"] = by_dataset["f1_rank"].groupby(level="strategy").mean()
    summary["datasets_best_f1"] = f1.eq(f1.max(axis=1), axis=0).sum()
    summary["datasets"] = len(f1)
    summary["seeds_per_dataset"] = results["seed"].nunique()
    summary["execution_device"] = results.groupby("strategy")[
        "execution_device"
    ].agg(execution_devices)
    if not deltas.empty:
        by_dataset_delta = deltas.groupby(level="dataset_name")
        means = by_dataset_delta.mean()
        summary["ssl_reference"] = pd.Series(
            "same supervised classifier", index=means.columns
        )
        summary["mean_f1_delta_vs_supervised"] = means.mean()
        summary["mean_within_dataset_delta_std"] = by_dataset_delta.std().mean()
        summary["datasets_improved"] = (means > TIE_TOLERANCE).sum()
        summary["datasets_tied"] = (means.abs() <= TIE_TOLERANCE).sum()
        summary["datasets_worsened"] = (means < -TIE_TOLERANCE).sum()
    return summary.sort_values(
        ["mean_f1_rank", "mean_f1_macro"], ascending=[True, False]
    )


def strategy_label(strategy, separator=" · "):
    method, _, model = strategy.partition(" / ")
    method_label = {"self_training": "Self-training"}.get(
        method, method.replace("_", " ").capitalize()
    )
    model_label = {"tabpfn_v2": "TabPFN v2"}.get(model, model.replace("_", " "))
    return separator.join(filter(None, (method_label, model_label)))


def style_axis(ax, *, grid_axis="x"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#CBD5E1")
    ax.tick_params(length=0, pad=6, labelcolor="#334155", labelsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color="#E2E8F0", linewidth=0.8)


def save_figure(fig, path, dpi):
    fig.savefig(path, dpi=dpi)
    fig.savefig(path.with_suffix(".pdf"))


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
        ax.set_title(
            strategy_label(strategy, "\n"), fontsize=10, fontweight="bold", pad=23
        )
        ax.text(
            0.5,
            1.025,
            "vs. same classifier, same label budget",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            color="#475569",
            fontsize=8,
        )
        style_axis(ax, grid_axis="y")
        ax.axhline(len(changes) - 0.25, color="#CBD5E1", linewidth=0.8)
        ax.axvline(0, color="#475569", linewidth=1, linestyle="--")
        ax.scatter(values, positions, color="#285F91", zorder=3)
        mean = values.mean()
        if values.count() > 1:
            leave_one_out = (values.sum() - values) / (values.count() - 1)
            ax.hlines(
                mean_position,
                leave_one_out.min(),
                leave_one_out.max(),
                linewidth=2,
                color="#AD4E13",
                zorder=3,
            )
        ax.scatter(mean, mean_position, marker="D", color="#AD4E13", zorder=4)
        ax.annotate(
            f"{mean:+.2f}",
            (mean, mean_position),
            xytext=(0, -8),
            textcoords="offset points",
            ha="center",
            va="top",
            color="#8F3C0D",
            fontsize=9,
            fontweight="bold",
        )
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda value, _: f"{value:+g}" if value else "0")
        )
    axes[0, 0].set_yticks([*positions, mean_position], [*changes.index, "Dataset mean"])
    axes[0, 0].set(xlim=(-limit, limit), ylim=(mean_position + 0.85, -0.6))
    fig.suptitle(
        "Paired differences in macro F1\n"
        f"{len(changes)} datasets · {fraction * 100:g}% labeled training data · "
        f"{test_size * 100:g}% test split",
        fontsize=14,
        fontweight="bold",
    )
    note = "Points: datasets · Diamonds: mean"
    if len(changes) > 1:
        note += " · Bars: range of means after omitting one dataset at a time"
    fig.supxlabel(f"Self-Training minus supervised (percentage points)\n{note}", fontsize=9)
    save_figure(fig, path, dpi)


def comparison_figure(summary, deltas, fraction, test_size, path, dpi):
    fig = Figure(
        figsize=(16 if not deltas.empty else 10, max(4.8, 0.36 * len(summary) + 2.5)),
        layout="constrained",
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
        "Predictive performance and runtime by strategy\n"
        f"{fraction * 100:g}% labeled training data · {test_size * 100:g}% test split",
        fontsize=14,
        fontweight="bold",
    )
    ranks, cost = axes[:2]
    ranks.plot(summary["mean_f1_rank"], range(len(summary)), "o", color="#285F91")
    ranks.invert_yaxis()
    ranks.set_xlim(0.75, len(summary) + 0.25)
    ranks.set_title("(a) Mean macro F1 rank", loc="left", fontweight="bold")
    ranks.set_xlabel("Mean dataset rank (1 = best)")
    style_axis(ranks)

    times = summary["mean_total_time_s"]
    scores = summary["mean_f1_macro"]
    by_time = scores.groupby(times).max().sort_index()
    frontier = by_time[by_time.gt(by_time.cummax().shift(fill_value=-np.inf))]
    cost.plot(
        frontier.index,
        frontier,
        color="#AD4E13",
        linestyle="--",
        marker="o",
        markersize=13,
        linewidth=1.4,
        label="Pareto frontier",
        zorder=2,
    )
    cost.scatter(
        times,
        scores,
        color="#285F91",
        s=105,
        zorder=3,
    )
    for position, (time, f1) in enumerate(zip(times, scores), start=1):
        cost.annotate(
            str(position),
            (time, f1),
            ha="center",
            va="center",
            fontsize=8,
            color="white",
        )
    ranks.set_yticks(
        range(len(summary)),
        [f"{i}. {strategy_label(label)}" for i, label in enumerate(summary.index, 1)],
    )
    if times.gt(0).all():
        cost.set_xscale("log")
    cost.set_title("(b) Macro F1 vs. runtime", loc="left", fontweight="bold")
    time_axis = "Mean fit + predict time (s)"
    if times.gt(0).all():
        time_axis += " · log scale"
    cost.set(xlabel=time_axis, ylabel="Mean macro F1")
    cost.margins(x=0.14, y=0.15)
    style_axis(cost, grid_axis="both")
    cost.legend(loc="lower left", frameon=False, fontsize=8)

    if not deltas.empty:
        ax = axes[2]
        limit = max(deltas.abs().to_numpy().max() * 100, 0.01)
        heat = ax.imshow(
            deltas * 100, cmap="BrBG", vmin=-limit, vmax=limit, aspect="auto"
        )
        ax.set_yticks(range(len(deltas)), deltas.index)
        ax.set_xticks(
            range(len(deltas.columns)),
            [strategy_label(column, "\n") for column in deltas],
        )
        ax.tick_params(length=0, labelsize=8, pad=6)
        ax.spines[:].set_visible(False)
        ax.set_title("(c) Paired differences by dataset", loc="left", fontweight="bold")
        for row, values in enumerate(deltas.to_numpy() * 100):
            for col, value in enumerate(values):
                color = "white" if abs(value) > 0.62 * limit else "#243447"
                ax.text(
                    col, row, f"{value:+.2f}", ha="center", va="center", color=color
                )
        fig.colorbar(heat, ax=ax, label="Macro F1 change (percentage points)")
    save_figure(fig, path, dpi)


def label_curve(summary, aulc, test_size, path, dpi):
    fig = Figure(figsize=(10, 4.8), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for (strategy, area), marker, line_style in zip(
        aulc["aulc_f1"].sort_values(ascending=False).items(),
        cycle(("o", "s", "^", "D", "P", "v", "X")),
        cycle(("-", "--", ":", "-.")),
    ):
        rows = summary.loc[summary["strategy"].eq(strategy)].sort_values(
            "label_fraction"
        )
        ax.plot(
            rows["label_fraction"],
            rows["mean_f1_macro"],
            marker=marker,
            markerfacecolor="none",
            linestyle=line_style,
            linewidth=1.8,
            clip_on=False,
            label=f"{strategy_label(strategy)} ({area:.3f})",
        )
    budgets = sorted(summary["label_fraction"].unique())
    if len(budgets) <= 8:
        ax.xaxis.set_major_locator(FixedLocator(budgets))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    low, high = ax.get_ylim()
    ax.set_ylim(max(0, low), min(1, high))
    ax.set(
        xlabel="Labeled share of training data",
        ylabel="Mean macro F1",
    )
    fig.suptitle(
        "Learning curves by labeling budget",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_title(
        f"{test_size * 100:g}% test split", loc="left", fontsize=10, color="#475569"
    )
    style_axis(ax, grid_axis="both")
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.03, 1),
        frameon=False,
        title="Strategy (normalized area under curve)",
        fontsize=9,
        title_fontsize=9,
    )
    save_figure(fig, path, dpi)


def analyse_run(run_dir: Path, output: Path | None = None, dpi: int = 160) -> None:
    results = add_tabpfn_reference(load_run(run_dir))
    output = output if output is not None else run_dir
    output.mkdir(parents=True, exist_ok=True)
    summaries = []
    dataset_reports = []
    pairwise_reports = []
    friedman_reports = []
    for (fraction, test_size), group in results.groupby(SETTINGS):
        deltas = paired_f1(group)
        metadata = [
            column
            for column in ("n_train", "n_classes", "minority_class_share")
            if column in group
        ]
        references_metrics = [
            "full_label_f1", "f1_delta_vs_full", "tabpfn_f1", "f1_delta_vs_tabpfn"
        ]
        by_dataset = group.groupby(["dataset_name", "strategy"])[
            [*REPORT_METRICS, *metadata, *references_metrics]
        ].mean()
        scores = ranked_scores(group, by_dataset)
        friedman_reports.append({
            "label_fraction": fraction,
            "test_size": test_size,
            **friedman_test(scores.unstack()),
        })
        by_dataset["ranked_score"] = scores
        by_dataset["f1_rank"] = scores.groupby(level="dataset_name").rank(
            method="average", ascending=False
        )
        summary = summarise(group, by_dataset, deltas)
        references = group.groupby("strategy")["full_label_reference"].first()
        summary["full_label_reference"] = references
        for metric in references_metrics:
            summary[f"mean_{metric}"] = by_dataset[metric].groupby(level="strategy").mean()
        dataset_deltas = deltas.groupby(level="dataset_name").mean()
        if not dataset_deltas.empty:
            paired_f1_figure(
                dataset_deltas,
                fraction,
                test_size,
                output / f"paired_f1_labels_{fraction}_test_{test_size}.png",
                dpi,
            )
        ranked = summary.dropna(subset=["mean_f1_rank"])
        eligible = by_dataset["f1_macro"].unstack().loc[:, ranked.index]
        pairwise_reports.append(
            pairwise_f1(eligible).assign(label_fraction=fraction, test_size=test_size)
        )
        if len(ranked) > 1:
            path = output / f"comparison_labels_{fraction}_test_{test_size}.png"
            paired = dataset_deltas.columns.intersection(ranked.index, sort=False)
            comparison_figure(ranked, dataset_deltas[paired], fraction, test_size, path, dpi)
        details = by_dataset[["f1_macro", *metadata, *references_metrics]].copy()
        details["full_label_reference"] = details.index.get_level_values("strategy").map(references)
        details["f1_rank"] = by_dataset["f1_rank"]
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
    pd.DataFrame(friedman_reports).to_csv(output / "friedman_f1.csv", index=False)
    pd.concat(pairwise_reports, ignore_index=True).to_csv(
        output / "pairwise_f1.csv", index=False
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
