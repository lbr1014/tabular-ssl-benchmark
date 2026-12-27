"""Execution utilities for benchmark experiments.
This module orchestrates dataset splitting, leakage-safe preprocessing,
learning-strategy execution, prediction, and evaluation for benchmark
experiments.
"""

import os
import warnings
from time import perf_counter

import numpy as np

from benchmark.experiment import (
    ExperimentConfig,
    ExperimentResult,
)
from datasets.dataset import TabularDataset
from datasets.preprocessing import (
    create_tabular_preprocessor,
    fit_transform_tabular,
    transform_tabular,
)
from datasets.split import create_ssl_split, profile_ids
from evaluation.calibration import compute_calibration_metrics
from evaluation.efficiency import measure_resources
from evaluation.metrics import (
    compute_classification_metrics,
    compute_probabilistic_metrics,
)
from models.base import BenchmarkClassifier
from config.matrix import ExperimentSpec
from models.factory import create_classifier
from models.tabpfn import create_tabpfn_v2
from collections.abc import Mapping

from ssl_methods.base import SSLMethod
from ssl_methods.factory import create_ssl_method
from utils.partitions import fingerprint

def run_experiment(
    *,
    dataset: TabularDataset,
    model: BenchmarkClassifier | None,
    ssl_method: SSLMethod,
    label_fraction: float,
    test_size: float,
    seed: int,
    cv_folds: int | None = None,
    fold: int | None = None,
    cv_group_duplicates: bool = False,
) -> ExperimentResult:
    """Run one benchmark experiment.
    The experiment creates a deterministic semi-supervised split, applies
    leakage-safe preprocessing, delegates model fitting to the selected learning
    strategy, and evaluates the fitted classifier exclusively on the held-out
    test partition.

    Args:
        dataset (TabularDataset): Dataset used by the experiment.
        model (BenchmarkClassifier | None): Classifier implementing the benchmark model interface or None for standalone methods.
        ssl_method (SSLMethod): Semi-supervised learning method to evaluate.
        label_fraction (float): Fraction of the training partition whose labels are available.
        test_size (float): Fraction of the complete dataset reserved for held-out testing.
        seed (int): Root random seed controlling the experiment split and model.

    Returns:
        ExperimentResult: Metrics, timing information, sample counts, and experiment
        metadata produced by the run.
    """

    if ssl_method.requires_base_model and model is None:
        raise ValueError(
            f"SSL method {ssl_method.name!r} requires a base model."
        )

    if not ssl_method.requires_base_model and model is not None:
        raise ValueError(
            f"SSL method {ssl_method.name!r} does not accept a base model."
        )

    profiles = profile_ids(dataset.X) if cv_folds else None
    if cv_group_duplicates and profiles is None:
        raise ValueError("cv_group_duplicates requires cv_folds.")
    try:
        split = create_ssl_split(
            dataset.y,
            label_fraction=label_fraction,
            test_size=test_size,
            seed=seed,
            cv_folds=cv_folds,
            fold=fold,
            groups=profiles if cv_group_duplicates else None,
        )
    except ValueError as exc:
        raise ValueError(
            f"Cannot split dataset {dataset.name!r} with seed={seed}, "
            f"label_fraction={label_fraction}, test_size={test_size}, fold={fold}: {exc}"
        ) from exc

    x_labeled = dataset.X.iloc[
        split.labeled_indices
    ]

    x_unlabeled = dataset.X.iloc[
        split.unlabeled_indices
    ]

    y_labeled = dataset.y.iloc[
        split.labeled_indices
    ]

    x_test = dataset.X.iloc[
        split.test_indices
    ]

    y_test = dataset.y.iloc[
        split.test_indices
    ]

    preprocessor = create_tabular_preprocessor(
        numerical_features=dataset.numerical_features,
        categorical_features=dataset.categorical_features,
    )

    x_labeled_transformed = fit_transform_tabular(
        preprocessor,
        x_labeled,
    )

    if len(x_unlabeled) > 0:
        x_unlabeled_transformed = transform_tabular(
            preprocessor,
            x_unlabeled,
        )
    else:
        x_unlabeled_transformed = x_labeled_transformed[:0].copy()

    x_test_transformed = transform_tabular(
        preprocessor,
        x_test,
    )

    device = model.execution_device if model is not None else "cpu"
    with measure_resources(device) as (resources, synchronize):
        fit_start = perf_counter()
        fitted_model, n_covered, trace = ssl_method.fit_with_diagnostics(
            model=model,
            x_labeled=x_labeled_transformed,
            y_labeled=y_labeled.to_numpy(),
            x_unlabeled=x_unlabeled_transformed,
        )
        synchronize()
        fit_time = perf_counter() - fit_start

        predict_start = perf_counter()
        probabilities = np.asarray(
            fitted_model.predict_proba(x_test_transformed), dtype=np.float64,
        )
        classes = fitted_model.classes_
        predictions = classes[probabilities.argmax(axis=1)]
        synchronize()
        predict_time = perf_counter() - predict_start

    y_test_array = y_test.to_numpy()

    metrics = {}

    metrics.update(
        compute_classification_metrics(
            y_test_array,
            predictions,
        )
    )

    metrics.update(
        compute_probabilistic_metrics(
            y_test_array,
            probabilities,
            classes,
        )
    )

    metrics.update(
        compute_calibration_metrics(
            y_test_array,
            probabilities,
            classes,
        )
    )

    config = ExperimentConfig(
        dataset_name=dataset.name,
        model_name=model.name if model is not None else None,
        ssl_method=ssl_method.name,
        ssl_params=ssl_method.params,
        label_fraction=label_fraction,
        seed=seed,
        test_size=test_size,
        cv_folds=cv_folds,
        fold=fold,
        cv_group_duplicates=cv_group_duplicates,
    )

    return ExperimentResult(
        config=config,
        metrics=metrics,
        fit_time=fit_time,
        predict_time=predict_time,
        n_train=len(split.train_indices),
        n_labeled=len(split.labeled_indices),
        n_unlabeled=len(split.unlabeled_indices),
        n_test=len(split.test_indices),
        metadata={
            "self_training_trace": trace,
            "n_unlabeled_covered": n_covered,
            "ssl_coverage": (
                n_covered / len(x_unlabeled)
                if n_covered is not None and len(x_unlabeled) else None
            ),
            "execution_device": device,
            "peak_ram_bytes": resources.peak_ram_bytes,
            "peak_gpu_bytes": resources.peak_gpu_bytes,
            "n_classes": len(classes),
            "minority_class_share": float(dataset.y.value_counts(normalize=True).min()),
            "dataset_source": dataset.source,
            "dataset_source_id": dataset.source_id,
            "dataset_source_version": dataset.source_version,
            "dataset_checksum": dataset.metadata.get("openml_details", {}).get("md5_checksum"),
            **({
                "cv_test_indices": split.test_indices.tolist(),
                "cv_test_profiles": profiles[split.test_indices].tolist(),
            } if profiles is not None else {}),
            "split_sha256": {
                name: fingerprint(indices)
                for name, indices in (
                    ("labeled", split.labeled_indices),
                    ("unlabeled", split.unlabeled_indices),
                    ("test", split.test_indices),
                )
            },
            "model_params": fitted_model.get_params(),
        },
    )

def run_supervised_experiment(
    *,
    dataset: TabularDataset,
    model: BenchmarkClassifier,
    label_fraction: float,
    test_size: float,
    seed: int,
    cv_folds: int | None = None,
    fold: int | None = None,
    cv_group_duplicates: bool = False,
) -> ExperimentResult:
    """Run one supervised reference experiment.
    This compatibility wrapper delegates execution to the generic experiment
    runner using the supervised learning strategy.

    Args:
        dataset: Dataset used by the experiment.
        model: Classifier implementing the benchmark model interface.
        label_fraction: Fraction of the training partition whose labels are
            available.
        test_size: Fraction of the complete dataset reserved for held-out
            testing.
        seed: Root random seed controlling the experiment split and model.

    Returns:
        ExperimentResult: Result produced by the supervised reference
        strategy.
    """
    return run_experiment(
        dataset=dataset,
        model=model,
        ssl_method=create_ssl_method("supervised"),
        cv_folds=cv_folds,
        fold=fold,
        cv_group_duplicates=cv_group_duplicates,
        label_fraction=label_fraction,
        test_size=test_size,
        seed=seed,
    )

def run_experiment_spec(
    spec: ExperimentSpec,
    dataset: TabularDataset,
) -> ExperimentResult:
    """Execute one experiment specification on a loaded dataset.
    The classifier and learning strategy are created from the identifiers
    stored in the experiment specification. Execution is then delegated to
    the generic experiment runner.

    Args:
        spec (ExperimentSpec): Experimental specification to execute.
        dataset (TabularDataset): Loaded tabular dataset used by the
            experiment.

    Returns:
        ExperimentResult: Result produced by the configured experiment.

    Raises:
        ValueError: If the loaded dataset does not match the dataset
            requested by the experiment specification.
    """
    if dataset.name != spec.dataset.name:
        raise ValueError(
            "Loaded dataset does not match experiment specification: "
            f"expected {spec.dataset.name!r}, "
            f"received {dataset.name!r}."
        )

    ssl_method = create_ssl_method(
        spec.ssl_method.name,
        **spec.ssl_method.params,
    )

    if spec.ssl_method.requires_base_model != ssl_method.requires_base_model:
        raise ValueError(
            f"Configured requires_base_model does not match "
            f"SSL method {ssl_method.name!r}."
        )

    model: BenchmarkClassifier | None = None

    if ssl_method.requires_base_model:
        if spec.model_name is None:
            raise ValueError(
                f"SSL method {ssl_method.name!r} requires a model name."
            )

        model = create_classifier(
            spec.model_name,
            seed=spec.seed,
        )
    elif spec.model_name is not None:
        raise ValueError(
            f"Standalone SSL method {ssl_method.name!r} "
            "must not specify a base model."
        )

    def execute():
        return run_experiment(
            dataset=dataset,
            model=model,
            ssl_method=ssl_method,
            label_fraction=spec.label_fraction,
            seed=spec.seed,
            test_size=spec.test_size,
            cv_folds=spec.cv_folds,
            fold=spec.fold,
            cv_group_duplicates=spec.cv_group_duplicates,
        )

    if (
        spec.model_name != "tabpfn_v2"
        or os.environ.get("TABPFN_V2_DEVICE", "auto") != "auto"
        or not model.execution_device.startswith("cuda")
    ):
        return execute()

    from torch import cuda

    try:
        return execute()
    except cuda.OutOfMemoryError:
        warnings.warn(
            f"CUDA out of memory on {dataset.name}. Retrying TabPFN on CPU.",
            RuntimeWarning,
        )
    # Restart the entire split so timings and metadata describe the CPU run.
    model = create_tabpfn_v2(spec.seed, force_cpu=True)
    ssl_method = create_ssl_method(spec.ssl_method.name, **spec.ssl_method.params)
    return execute()

def run_benchmark_matrix(
    matrix: tuple[ExperimentSpec, ...],
    datasets: Mapping[str, TabularDataset],
) -> tuple[ExperimentResult, ...]:
    """Execute all experiment specifications in a benchmark matrix.

    Args:
        matrix (tuple[ExperimentSpec, ...]): Ordered experiment
            specifications to execute.
        datasets (Mapping[str, TabularDataset]): Preloaded datasets keyed
            by dataset name.

    Returns:
        tuple[ExperimentResult, ...]: Experiment results in the same order
        as the input matrix.

    Raises:
        TypeError: If matrix is not a tuple.
        ValueError: If an experiment references a dataset that has not
            been provided.
    """
    if not isinstance(matrix, tuple):
        raise TypeError(
            "matrix must be a tuple of ExperimentSpec instances."
        )

    results = []

    for spec in matrix:
        try:
            dataset = datasets[spec.dataset.name]
        except KeyError as exc:
            raise ValueError(
                "Dataset required by experiment specification "
                f"is not loaded: {spec.dataset.name!r}."
            ) from exc

        result = run_experiment_spec(
            spec=spec,
            dataset=dataset,
        )

        results.append(result)

    return tuple(results)
