"""Validate a benchmark run and report the comparisons between strategies."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.comparisons import PAIR, add_tabpfn_reference, pairwise_f1
from analysis.figures import (
    REFERENCES, comparison_figure, label_curve, paired_f1_figure, retention_figure,
    save_figure, savings_figure, seed_stability_figure, tabpfn_figure,
)
from analysis.label_efficiency import retention_reports, threshold_reports
from analysis.seed_stability import F1_RANK_DECIMALS, seed_reports
from analysis.statistics import TIE_TOLERANCE, add_holm, friedman_test, wilcoxon_pairs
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
    if results["label_fraction"].eq(1).all():
        return pd.DataFrame(index=scores.index)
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


def analyse_run(run_dir: Path, output: Path | None = None, dpi: int = 300) -> None:
    results = add_tabpfn_reference(load_run(run_dir))
    output = output if output is not None else run_dir
    output.mkdir(parents=True, exist_ok=True)
    summaries = []
    dataset_reports = []
    pairwise_reports = []
    friedman_reports = []
    wilcoxon_reports = []
    seed_details = []
    seed_summaries = []
    for (fraction, test_size), group in results.groupby(SETTINGS):
        deltas = paired_f1(group)
        metadata = [
            column
            for column in ("n_train", "n_labeled", "n_classes", "minority_class_share")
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
        if fraction < 1 and not dataset_deltas.empty:
            save_figure(
                paired_f1_figure(dataset_deltas, fraction, test_size),
                output / f"paired_f1_labels_{fraction}_test_{test_size}.png",
                dpi,
            )
        ranked = summary.dropna(subset=["mean_f1_rank"])
        per_seed, stability = seed_reports(group, ranked.index, deltas)
        seed_details.append(per_seed)
        seed_summaries.append(stability)
        eligible = by_dataset["f1_macro"].unstack().loc[:, ranked.index]
        wilcoxon_reports.append(
            wilcoxon_pairs(eligible).assign(label_fraction=fraction, test_size=test_size)
        )
        pairwise_reports.append(
            pairwise_f1(eligible).assign(label_fraction=fraction, test_size=test_size)
        )
        if len(ranked) > 1:
            path = output / f"comparison_labels_{fraction}_test_{test_size}.png"
            save_figure(comparison_figure(ranked, fraction, test_size), path, dpi)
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
    seed_results = pd.concat(seed_details, ignore_index=True)
    seed_results.to_csv(output / "seed_scores.csv", index=False)
    for test_size, subset in seed_results.groupby("test_size"):
        plot = seed_stability_figure(subset)
        if plot is not None:
            save_figure(plot, output / f"seed_stability_test_{test_size}.png", dpi)
    pd.concat(seed_summaries, ignore_index=True).to_csv(
        output / "seed_stability.csv", index=False
    )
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
        dataset_comparison = pd.concat(dataset_reports, ignore_index=True)
        dataset_comparison.to_csv(output / "dataset_comparison.csv", index=False)
        retention, efficiency = retention_reports(dataset_comparison)
        retention.to_csv(output / "label_efficiency_by_dataset.csv", index=False)
        efficiency.to_csv(output / "label_efficiency.csv", index=False)
        thresholds, savings = threshold_reports(retention)
        thresholds.to_csv(output / "label_thresholds_by_dataset.csv", index=False)
        savings.to_csv(output / "label_savings.csv", index=False)
        for test_size, group in efficiency.groupby("test_size"):
            retention_plot = retention_figure(group)
            if retention_plot is not None:
                save_figure(retention_plot, output / f"label_retention_test_{test_size}.png", dpi)
            subset = savings[savings.test_size.eq(test_size)]
            for reference in REFERENCES:
                plot = savings_figure(subset, reference)
                if plot is not None:
                    save_figure(plot, output / f"label_savings_{reference}_test_{test_size}.png", dpi)
    add_holm(pd.DataFrame(friedman_reports)).to_csv(output / "friedman_f1.csv", index=False)
    # Also control all pairwise claims across budgets, separately from Friedman.
    add_holm(pd.concat(wilcoxon_reports, ignore_index=True), "_all").to_csv(
        output / "wilcoxon_f1.csv", index=False
    )
    pairs = pd.concat(pairwise_reports, ignore_index=True)
    for test_size, subset in pairs.groupby("test_size"):
        forest = tabpfn_figure(subset, test_size)
        if forest is not None:
            save_figure(forest, output / f"tabpfn_f1_test_{test_size}.png", dpi)
    pairs.to_csv(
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
            save_figure(
                label_curve(group, aulc, test_size),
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
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    try:
        analyse_run(args.run_dir, args.output, args.dpi)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Analysis failed: {exc}\n")


if __name__ == "__main__":
    main()
