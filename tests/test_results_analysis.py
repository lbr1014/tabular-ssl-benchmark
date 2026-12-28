"""Verify analysis of an exported benchmark run."""

import json
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pandas as pd
import pytest

from benchmark.orchestrator import run_and_save_benchmark
from config.models import BenchmarkConfig, DatasetConfig, SSLMethodConfig


def test_analysis_reports_full_evaluation_and_checks_fingerprints(
    tmp_path,
    monkeypatch,
    mixed_dataset,
):
    dataset = replace(mixed_dataset, source_id=61)
    monkeypatch.setattr("benchmark.orchestrator.load_openml_dataset", lambda _: dataset)
    run_and_save_benchmark(
        datasets=(DatasetConfig(name=dataset.name, openml_id=61),),
        benchmark=BenchmarkConfig(
            models=("logistic_regression",),
            ssl_methods=(
                SSLMethodConfig(name="supervised"),
                SSLMethodConfig(name="self_training"),
                SSLMethodConfig(name="label_spreading", requires_base_model=False),
            ),
            label_fractions=(0.2, 0.6),
            seeds=(42,),
            test_size=0.2,
        ),
        output_dir=tmp_path,
    )
    script = Path(__file__).resolve().parents[1] / "scripts" / "analyse_results.py"
    analysis = run_path(str(script))
    # String inference can turn JSON null into NaN for standalone methods.
    if hasattr(pd.options, "future") and hasattr(pd.options.future, "infer_string"):
        with pd.option_context("future.infer_string", True):
            inferred = analysis["load_run"](tmp_path)
        standalone = inferred.loc[inferred["model_name"].isna(), "strategy"]
        assert standalone.tolist() == ["label_spreading", "label_spreading"]
    analysis["analyse_run"](tmp_path, dpi=50)

    comparison = pd.read_csv(tmp_path / "comparison.csv")
    stability = pd.read_csv(tmp_path / "seed_stability.csv")
    assert stability.seeds.eq(1).all()
    assert stability[["std_f1_across_seeds", "std_rank_across_seeds",
                      "seeds_improved_pct", "min_gain_without_seed"]].isna().all().all()
    assert not list(tmp_path.glob("seed_stability_*.png"))
    for fraction in (0.2, 0.6):
        figure = tmp_path / f"paired_f1_labels_{fraction}_test_0.2.png"
        assert figure.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert figure.with_suffix(".pdf").read_bytes().startswith(b"%PDF-")
    assert (
        comparison[
            [
                "mean_auprc",
                "mean_roc_auc",
                "mean_brier_score",
                "mean_ece",
                "mean_nll",
                "mean_peak_ram_bytes",
            ]
        ]
        .notna()
        .all()
        .all()
    )
    ssl = comparison[comparison["strategy"].str.startswith("self_training")]
    assert ssl["mean_ssl_coverage"].between(0, 1).all()
    assert ssl["mean_f1_delta_vs_supervised"].notna().all()
    graph = comparison[comparison["strategy"].eq("label_spreading")]
    assert len(graph) == 2
    assert graph[["ssl_reference", "mean_f1_delta_vs_supervised", "datasets_improved"]].isna().all().all()
    assert comparison["mean_peak_gpu_bytes"].isna().all()
    assert comparison["mean_f1_delta_vs_full"].isna().all()
    assert comparison["mean_f1_delta_vs_tabpfn"].isna().all()
    efficiency = pd.read_csv(tmp_path / "label_efficiency.csv")
    assert efficiency["datasets_with_reference"].eq(0).all()
    assert efficiency["mean_retention_pct"].isna().all()
    assert efficiency["mean_retention_vs_tabpfn_pct"].isna().all()
    savings = pd.read_csv(tmp_path / "label_savings.csv")
    assert savings.datasets_with_reference.eq(0).all()
    assert savings.mean_savings_pct_reached.isna().all()
    assert not list(tmp_path.glob("label_savings_*.png"))
    assert not list(tmp_path.glob("label_retention_*.png"))

    expected_aulc = comparison.groupby("strategy")["mean_f1_macro"].mean()
    aulc = pd.read_csv(tmp_path / "learning_curve_auc.csv").set_index("strategy")
    assert aulc["aulc_f1"].to_dict() == pytest.approx(expected_aulc.to_dict())
    details = pd.read_csv(tmp_path / "dataset_comparison.csv")
    assert details["tabpfn_f1"].isna().all()
    graph_details = details[details["strategy"].eq("label_spreading")]
    assert graph_details["f1_delta_vs_supervised"].isna().all()
    assert details["f1_gap_to_best"].ge(0).all()
    assert details["minority_class_share"].eq(0.5).all()

    results = tmp_path / "results.jsonl"
    rows = [
        json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()
    ]
    trained = next(row for row in rows if row["ssl_method"] == "self_training")
    original = trained["ssl_params"].copy()
    trained["ssl_params"]["confidence_threshold"] = 0.123
    results.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    with pytest.raises(ValueError, match="Mismatched SSL parameters"):
        analysis["load_run"](tmp_path)
    trained["ssl_params"] = original
    for row in rows:
        if row["label_fraction"] == 0.6:
            row["split_sha256"]["test"] = "0" * 64
    results.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    with pytest.raises(ValueError, match="across fractions"):
        analysis["load_run"](tmp_path)
    for row in rows:
        row["split_sha256"] = dict.fromkeys(("labeled", "unlabeled", "test"))
    results.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete split fingerprints"):
        analysis["load_run"](tmp_path)


def test_execution_devices_preserve_cpu_fallback():
    script = Path(__file__).resolve().parents[1] / "scripts" / "analyse_results.py"
    devices = run_path(str(script))["execution_devices"]
    assert devices(pd.Series(["cuda:0", "cpu", "cuda:0"])) == "cpu, cuda:0"
    assert devices(pd.Series(["cpu", "cpu"])) == "cpu"
    assert devices(pd.Series([pd.NA])) is None


def test_full_budget_rankings_keep_curve_endpoints(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts" / "analyse_results.py"
    analysis = run_path(str(script))
    rows = []
    for fraction in (0.5, 1.0):
        for method, model, score in [
            ("supervised", "lr", 0.9),
            ("self_training", "lr", 0.9),
            ("label_spreading", None, 0.8),
            ("self_training", "rf", 0.8),
        ]:
            rows.append(dict(
                dataset_name="sample", seed=1, test_size=0.2, label_fraction=fraction,
                n_train=20, n_labeled=int(20 * fraction),
                ssl_method=method, model_name=model, execution_device="cpu",
                strategy=f"{method} / {model}" if model else method,
                **{metric: score for metric in analysis["REPORT_METRICS"]},
            ))
    data = analysis["add_full_label_reference"](pd.DataFrame(rows))
    analyse = analysis["analyse_run"]
    monkeypatch.setitem(analyse.__globals__, "load_run", lambda _: data)
    monkeypatch.setitem(analyse.__globals__, "save_figure", lambda *args: None)
    analyse(tmp_path)
    for filename, column in [
        ("comparison.csv", "mean_f1_rank"),
        ("dataset_comparison.csv", "f1_rank"),
    ]:
        report = pd.read_csv(tmp_path / filename)
        full = report[report.label_fraction.eq(1)].set_index("strategy")
        assert pd.isna(full.loc["self_training / lr", column])
        assert full.loc["supervised / lr", column] == 1
        assert full.loc["label_spreading", column] == 2.5
        assert full.loc["self_training / rf", column] == 2.5
        assert sorted(report.loc[report.label_fraction.eq(0.5), column]) == [1.5, 1.5, 3.5, 3.5]
    assert pd.isna(full.loc["self_training / lr", "f1_gap_to_best"])
    assert pd.isna(full.loc["self_training / lr", "f1_delta_vs_supervised"])
    seeds = pd.read_csv(tmp_path / "seed_scores.csv")
    full_seeds = seeds[seeds.label_fraction.eq(1)]
    assert len(full_seeds) == 3
    assert "self_training / lr" not in full_seeds.strategy.values
    assert full_seeds.mean_ssl_gain.isna().all()
    retention = pd.read_csv(tmp_path / "label_efficiency_by_dataset.csv")
    lr = retention[retention.strategy.eq("self_training / lr")]
    assert lr.full_label_reference.eq("supervised / lr").all()
    assert lr.retention_pct.tolist() == pytest.approx([100, 100])
    thresholds = pd.read_csv(tmp_path / "label_thresholds_by_dataset.csv")
    assert thresholds.loc[thresholds.strategy.eq("self_training / lr") &
                          thresholds.reference.eq("own"), "labels_needed"].tolist() == [10]*3
    pairs = pd.read_csv(tmp_path / "pairwise_f1.csv")
    friedman = pd.read_csv(tmp_path / "friedman_f1.csv")
    assert friedman["strategies"].tolist() == [4, 3]
    assert friedman["status"].eq("insufficient_data").all()
    assert friedman["p_value"].isna().all()
    assert friedman["p_holm"].isna().all()
    assert friedman["holm_family_size"].eq(2).all()
    signed = pd.read_csv(tmp_path / "wilcoxon_f1.csv")
    assert signed.groupby("label_fraction").size().to_dict() == {0.5: 6, 1.0: 3}
    assert signed["holm_family_size_all"].eq(9).all()
    assert signed["reject_holm_all"].isna().all()
    assert pairs[["mean_f1_delta_ci95_low", "mean_f1_delta_ci95_high"]].isna().all().all()
    assert pairs.groupby("label_fraction").size().to_dict() == {0.5: 12, 1.0: 6}
    assert pairs["strategy"].ne(pairs["reference"]).all()
    full_pairs = pairs.loc[pairs.label_fraction.eq(1)]
    assert not full_pairs[["strategy", "reference"]].eq("self_training / lr").any().any()
    assert pairs[["wins", "ties", "losses"]].sum(axis=1).eq(1).all()
    auc = pd.read_csv(tmp_path / "learning_curve_auc.csv").set_index("strategy")
    assert auc.loc["self_training / lr", "aulc_f1"] == pytest.approx(0.9)


def test_full_reference_pairs_seeds_and_uses_fully_labeled_graph():
    script = Path(__file__).resolve().parents[1] / "scripts" / "analyse_results.py"
    pair = run_path(str(script))["add_full_label_reference"]
    rows = pd.DataFrame([
        ("supervised / lr", 1, 1.0, 0.9),
        ("supervised / lr", 2, 1.0, 0.7),
        ("self_training / lr", 2, 0.1, 0.6),
        ("label_spreading", 1, 1.0, 0.8),
        ("label_spreading", 1, 0.1, 0.5),
        ("self_training / rf", 1, 0.1, 0.4),
    ], columns=["strategy", "seed", "label_fraction", "f1_macro"])
    rows["ssl_method"] = rows.strategy.str.split(" / ").str[0]
    result = pair(rows.assign(dataset_name="sample", test_size=0.2))
    assert result.loc[2, "f1_delta_vs_full"] == pytest.approx(-0.1)
    assert result.loc[4, "f1_delta_vs_full"] == pytest.approx(-0.3)
    assert pd.isna(result.loc[5, "f1_delta_vs_full"])
