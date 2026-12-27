"""Reproducible stratified CV, paired evaluation and fold-level provenance."""

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
import pytest

from analysis.comparisons import add_tabpfn_reference
from analysis.cross_validation import summarize_folds
from benchmark import runner
from benchmark.experiment import ExperimentConfig
from benchmark.orchestrator import run_and_save_benchmark
from config.loader import load_benchmark_config
from config.matrix import generate_experiment_matrix
from config.models import BenchmarkConfig, DatasetConfig, SSLMethodConfig
from datasets.split import create_ssl_split
from ssl_methods.self_training import SelfTrainingMethod
from utils.partitions import fingerprint


ROOT = Path(__file__).resolve().parents[1]


def test_cv_config_and_unique_specs():
    config = load_benchmark_config(ROOT / "configs" / "benchmark_cv.yaml")
    assert config.cv_folds == 5 and config.test_size == 0.2
    dataset = DatasetConfig(name="iris", openml_id=61)
    specs = generate_experiment_matrix((dataset,), config)
    assert len(specs) == len({spec.spec_id for spec in specs}) == 175
    assert {spec.fold for spec in specs} == set(range(1, 6))
    nearby = replace(specs[0], label_fraction=specs[0].label_fraction + 1e-10)
    assert nearby.spec_id != specs[0].spec_id
    with pytest.raises(ValueError, match="test_size"):
        replace(config, test_size=0.25)
    for bad in (0, 1, True, 2.5):
        with pytest.raises(ValueError, match="cv_folds"):
            replace(config, cv_folds=bad)
    with pytest.raises(ValueError, match="fold"):
        replace(specs[0], fold=None)
    with pytest.raises(ValueError, match="fold"):
        ExperimentConfig("iris", "random_forest", "supervised", 0.1, 1, fold=1)


@pytest.mark.parametrize("key", ["cv_folds", "test_size"])
def test_empty_protocol_setting_does_not_silently_select_holdout(tmp_path, key):
    source = (ROOT / "configs" / "benchmark_cv.yaml").read_text(encoding="utf-8")
    path = tmp_path / "empty.yaml"
    path.write_text(source.replace("cv_folds: 5", f"{key}:"), encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        load_benchmark_config(path)


def test_cv_tabpfn_reference_is_paired_by_fold():
    scores = pd.DataFrame(
        {
            "fold": [1, 2, 2, 1],
            "ssl_method": ["supervised"] * 2 + ["self_training"] * 2,
            "f1_macro": [0.6, 0.8, 0.9, 0.4],
        }
    ).assign(
        dataset_name="a",
        model_name="tabpfn_v2",
        seed=1,
        label_fraction=0.5,
        test_size=0.5,
    )
    paired = add_tabpfn_reference(scores)
    assert paired.f1_delta_vs_tabpfn.tolist() == pytest.approx([0, 0, 0.1, -0.2])


def test_cv_preprocessing_and_self_training_are_isolated_by_fold(mixed_dataset, monkeypatch):
    dataset = mixed_dataset
    config = BenchmarkConfig(
        models=("logistic_regression",), ssl_methods=(SSLMethodConfig("self_training"),),
        label_fractions=(0.2,), seeds=(1,), cv_folds=3,
    )
    specs = generate_experiment_matrix((DatasetConfig(dataset.name, 61),), config)
    preprocessors, models = [], []
    original_fit = runner.fit_transform_tabular
    original_training = SelfTrainingMethod.fit_with_diagnostics

    def observe_fit(preprocessor, frame):
        preprocessors.append(preprocessor)
        pd.testing.assert_frame_equal(frame, dataset.X.iloc[split.labeled_indices])
        return original_fit(preprocessor, frame)

    def observe_training(self, *, model, x_labeled, y_labeled, x_unlabeled):
        models.append(model)
        np.testing.assert_array_equal(y_labeled, dataset.y.iloc[split.labeled_indices])
        for matrix, indices in (
            (x_labeled, split.labeled_indices), (x_unlabeled, split.unlabeled_indices)
        ):
            expected = runner.transform_tabular(preprocessors[-1], dataset.X.iloc[indices])
            np.testing.assert_allclose(matrix, expected)
        return original_training(
            self, model=model, x_labeled=x_labeled, y_labeled=y_labeled, x_unlabeled=x_unlabeled
        )

    monkeypatch.setattr(runner, "fit_transform_tabular", observe_fit)
    monkeypatch.setattr(SelfTrainingMethod, "fit_with_diagnostics", observe_training)
    for spec in specs:
        split = create_ssl_split(dataset.y, 0.2, 1 / 3, 1, 3, spec.fold)
        runner.run_experiment_spec(spec, dataset)
    assert len(set(map(id, preprocessors))) == len(set(map(id, models))) == 3


def test_cv_end_to_end_and_invalid_artifacts(tmp_path, mixed_dataset, monkeypatch):
    dataset = replace(mixed_dataset, source_id=61)
    monkeypatch.setattr("benchmark.orchestrator.load_openml_dataset", lambda _: dataset)
    config = BenchmarkConfig(
        models=("logistic_regression",),
        ssl_methods=(
            SSLMethodConfig("supervised"),
            SSLMethodConfig("self_training"),
            SSLMethodConfig("label_spreading", requires_base_model=False),
        ),
        label_fractions=(0.2, 1.0),
        seeds=(1, 2),
        cv_folds=3,
    )
    run_and_save_benchmark(
        datasets=(DatasetConfig(dataset.name, 61),),
        benchmark=config,
        output_dir=tmp_path,
    )
    analysis = run_path(str(ROOT / "scripts" / "analyse_results.py"))
    analyse = analysis["analyse_run"]
    monkeypatch.setitem(analyse.__globals__, "save_figure", lambda *args: None)
    raw = analysis["load_run"](tmp_path)
    assert raw.experiment_id.nunique() == len(raw) == 36
    assert set(raw.n_test) == {33, 34}
    for _, rows in raw.groupby(["seed", "fold"]):
        assert len({h["test"] for h in rows.split_sha256}) == 1
        assert rows[rows.ssl_method.ne("label_spreading")].full_label_f1.nunique() == 1
    analyse(tmp_path)
    cv = pd.read_csv(tmp_path / "cv_by_seed.csv")
    assert len(cv) == 12
    assert cv.cv_folds.eq(3).all()
    keys = ["strategy", "label_fraction", "seed"]
    grouped = raw.groupby(keys).f1_macro
    check = cv.set_index(keys).sort_index()
    np.testing.assert_allclose(check.f1_macro, grouped.mean())
    np.testing.assert_allclose(check.fold_f1_std, grouped.std(), atol=1e-12)
    assert cv.loc[cv.n_unlabeled.eq(0), "ssl_coverage"].isna().all()
    uneven = add_tabpfn_reference(raw.query(
        "ssl_method == 'self_training' and seed == 1 and label_fraction == 0.2"
    ))
    uneven["ssl_coverage"] = uneven.fold.eq(1).astype(float)
    uneven["n_unlabeled_covered"] = uneven.ssl_coverage * uneven.n_unlabeled
    pooled = summarize_folds(uneven, ["f1_macro", "ssl_coverage"])
    expected = uneven.n_unlabeled_covered.sum() / uneven.n_unlabeled.sum()
    assert pooled.ssl_coverage.iloc[0] == pytest.approx(expected)
    assert expected != pytest.approx(uneven.ssl_coverage.mean())
    with pytest.raises(ValueError, match="Incomplete"):
        summarize_folds(pd.concat([uneven, uneven.iloc[:1]]), ["f1_macro"])
    summary = pd.read_csv(tmp_path / "comparison.csv")
    assert summary.seeds_per_dataset.eq(2).all() and summary.datasets.eq(1).all()
    assert pd.read_csv(tmp_path / "friedman_f1.csv").datasets.eq(1).all()
    assert pd.read_csv(tmp_path / "seed_stability.csv").seeds.eq(2).all()
    thresholds = pd.read_csv(tmp_path / "label_thresholds_by_dataset.csv")
    np.testing.assert_allclose(thresholds.n_train, 200 / 3)
    records = tmp_path / "results.jsonl"
    rows = [
        json.loads(line) for line in records.read_text(encoding="utf-8").splitlines()
    ]

    def reject(invalid, message):
        records.write_text("\n".join(map(json.dumps, invalid)), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            analysis["load_run"](tmp_path)

    reject(rows[1:], "missing")
    reject([dict(rows[0], fold=2), *rows[1:]], "configuration")
    reject([dict(rows[0], auprc=None), *rows[1:]], "auprc")
    reject([dict(rows[0], f1_macro=1.5), *rows[1:]], "f1_macro")
    reject([dict(rows[0], predict_time=-1.0), *rows[1:]], "Negative")
    reject([dict(rows[0], cv_test_indices=[]), *rows[1:]], "Invalid CV test indices")
    reject([dict(r, dataset_source_version=r["seed"]) for r in rows], "dataset version")
    reject([dict(r, dataset_checksum=str(r["fold"])) for r in rows], "checksum")
    reject([dict(rows[0], ssl_coverage=2), *rows[1:]], "coverage")
    invalid = deepcopy(rows)
    for row in invalid:
        row["split_sha256"]["test"] = "0" * 64
    reject(invalid, "Invalid CV test indices")

    # Distinct and individually valid fingerprints can still hide overlap.
    by_fold = {r["fold"]: r["cv_test_indices"] for r in rows if r["seed"] == 1}
    for repeated, message in [(False, "Overlapping"), (True, "repeated test folds")]:
        invalid = deepcopy(rows)
        for row in invalid:
            if row["fold"] == 3 and row["seed"] == 1:
                indices = row["cv_test_indices"]
                if repeated:
                    indices[:] = by_fold[2]
                else:
                    indices[0] = by_fold[2][0]
                row["split_sha256"]["test"] = fingerprint(indices)
        reject(invalid, message)
