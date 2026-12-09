# Tabular SSL Benchmark

> Reproducible benchmarking framework for classical and modern semi-supervised learning methods on tabular data, with a particular focus on TabPFN.

## Overview

**Tabular SSL Benchmark** is a reproducible experimental framework for evaluating supervised and semi-supervised learning methods on tabular classification problems.

The project is designed to provide a controlled environment for comparing classical machine learning approaches with modern tabular models, with a particular interest in studying TabPFN under limited-label and semi-supervised learning settings.

The benchmark emphasizes:

- Reproducible dataset splitting and experiment execution.
- Controlled labeled-data fractions.
- Consistent evaluation across models and methods.
- Classification, probabilistic, and calibration metrics.
- Experiment provenance and persistent run artifacts.

## Current status

The benchmark supports supervised reference experiments and confidence-based Self-Training with Logistic Regression, Random Forest and optional TabPFN v2. Label Spreading is available as a standalone classical SSL method. This infrastructure includes:

- YAML-based experiment configuration.
- OpenML dataset loading.
- Deterministic train/test and labeled/unlabeled splits.
- Experiment specifications and execution with optional base classifiers.
- Classification, probabilistic, and calibration metrics.
- Experiment result serialization.
- Benchmark-level metadata and configuration persistence.
- CSV and JSONL result export.
- Command-line benchmark execution.
- Automated unit and integration tests.

## Benchmark design

Each benchmark experiment is defined by a combination of dataset, learning strategy, optional base classifier, labeled-data fraction, random seed, test-set fraction.

For every experiment, the dataset is first divided into training and held-out test partitions. The training partition is subsequently divided into labeled and unlabeled subsets according to the requested label fraction.

The test set remains isolated from model training and is used exclusively for final evaluation.

### Model-dependent and standalone strategies

Model-dependent strategies receive a base classifier:

- `supervised` trains it exclusively on labeled samples.
- `self_training` iteratively adds confident pseudo-labeled samples.

Standalone strategies create their own classifier and do not receive a
base model. The framework represents this distinction through
`requires_base_model`:

- `true`: generate experiments for each configured base classifier.
- `false`: generate one experiment per dataset, label fraction, and seed,
  without multiplying it by the configured base classifiers.

The configured requirement must match the strategy implementation.
Incompatible configurations are rejected before dataset loading.

For standalone experiments, `model_name` is `None` internally and the
experiment identifier contains `__model-standalone__`. The strategy name
identifies the algorithm.

Label Spreading builds its graph from the labeled and unlabeled training rows. It predicts held-out rows using the fitted graph. Queries without class evidence receive uniform class probabilities.

## Repository structure

```text
tabular-ssl-benchmark/
├── configs/
│   ├── benchmark.yaml  # Global experimental settings for the benchmark
│   └── datasets.yaml   # Dataset catalogue used by the benchmark   
├── src/
│   ├── benchmark/      # Experiment execution, orchestration and persistence
│   ├── config/         # Validated configuration and experiment matrices
│   ├── datasets/       # Dataset loading and reproducible splitting
│   ├── evaluation/     # Classification and calibration metrics
│   ├── models/         # Benchmark model interfaces and implementations
│   ├── ssl_methods/            # Supervised and semi-supervised learning methods
│   └── utils/          # Shared reproducibility utilities
├── tests/
│   ├── config/
│   │   └── smoke/      # Minimal real benchmark configuration
│   └── ...             # Unit and integration tests
├── pyproject.toml
└── README.md
```

## Installation

Clone the repository and create a Python virtual environment:

```bash
git clone <repository-url>
cd tabular-ssl-benchmark

python -m venv .venv
```

Activate the environment and install the project in editable mode:

```bash
python -m pip install -e .
```

The editable installation also exposes the benchmark command-line interface:

```bash
tabular-ssl-benchmark --help
```

## Configuration

Benchmark execution is controlled through separate YAML files for dataset
selection and experiment configuration.

1) **Dataset configuration**: each enabled dataset is loaded from OpenML using its numeric dataset
identifier. The configured name is the local experiment name, including when it differs from the OpenML name.

2) **Benchmark configuration**: the benchmark matrix is generated from the configured datasets, learning strategies, applicable base classifiers, label fractions, and random seeds. Each strategy declares `requires_base_model`, which must match its implementation. The variable ```test_size``` controls the fraction of the dataset reserved exclusively for final evaluation.

## Running the benchmark

The version 1 catalogue contains seven OpenML datasets: Iris, Breast Cancer
Wisconsin, Diabetes, German Credit, Tic-Tac-Toe, Blood Transfusion, and Vehicle.
With a 20% test split, each training pool fits within TabPFN v2's default
1,000-row CPU limit even after adding pseudo-labels.
The full configuration runs seven model/strategy combinations
at five label fractions and five seeds, for **1,225 experiments**.

On Windows PowerShell, install the TabPFN extra and set the path to your local
v2 classifier checkpoint. Run these commands from the repository root with
the virtual environment created during installation:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[tabpfn]"
$env:TABPFN_V2_CHECKPOINT = (Resolve-Path '.venv/tabpfn-v2-classifier.ckpt' -ErrorAction Stop).Path
$env:SCIKIT_LEARN_DATA = Join-Path (Get-Location) 'data/cache'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
```

Adjust the checkpoint path if you stored it elsewhere. For a first run, the
49-experiment pilot covers one fraction and seed across all seven datasets:

```powershell
.\.venv\Scripts\tabular-ssl-benchmark.exe --datasets-config configs/datasets.yaml --benchmark-config tests/config/smoke/test_tabpfn_benchmark.yaml --output-dir results/v1-pilot
if ($LASTEXITCODE -eq 0) { .\.venv\Scripts\python.exe scripts/analyse_results.py results/v1-pilot }
```

Once the pilot is verified, use the full configuration and a separate output
directory:

```powershell
.\.venv\Scripts\tabular-ssl-benchmark.exe --datasets-config configs/datasets.yaml --benchmark-config configs/benchmark.yaml --output-dir results/v1
if ($LASTEXITCODE -eq 0) { .\.venv\Scripts\python.exe scripts/analyse_results.py results/v1 }
```

TabPFN runs on CPU in this configuration and can dominate runtime, especially
when Self-Training refits it on progressively larger labeled sets. The CLI writes
the run artifacts after the matrix completes.

The analysis checks coverage against the saved configuration, experiment
uniqueness, and matching split fingerprints. It writes `summary.csv` with
mean and sample standard deviation across seeds and `paired_deltas.csv` with
Self-Training minus supervised differences for each classifier on each split.
Positive differences indicate improvement for accuracy, balanced accuracy,
macro F1 and ROC AUC. Negative differences indicate improvement for log loss,
Brier score and ECE. Timing differences are reported in seconds.

A benchmark run can be executed using this command:

```bash
tabular-ssl-benchmark \
    --datasets-config path/to/datasets.yaml \
    --benchmark-config path/to/benchmark.yaml \
    --output-dir results/my-run
```

The command loads and validates the configuration, executes the complete experiment matrix and persists the resulting artifacts in the selected output directory.

## Output artifacts

Each persisted benchmark run generates the following artifacts in ```results/my-run/```:

- ```config.json```: contains the validated effective configuration used by the benchmark.
- ```metadata.json```: records the UTC creation time, Python and installed package versions, execution platform, configured thread limits, Git commit, working-tree status and number of experiments.
- ```results.jsonl```: stores one serialized record per experiment.
- ```results.csv```: provides the same experiment results in tabular form for subsequent statistical analysis.

Results preserve the learning strategy name and its effective parameters. For standalone experiments, `model_name` is stored as `null` in JSONL and as an empty cell in CSV. Their identifiers contain `__model-standalone__`. Supervised and standalone results share the same output columns.

Each result includes the fitted classifier parameters, the OpenML dataset ID and version, its source checksum when supplied by OpenML, and SHA-256 fingerprints of the ordered labeled, unlabeled, and test row indices.

## Reproducibility

The benchmark is designed around deterministic and traceable experiment execution.

- Random seeds are propagated through dataset splitting and model creation. Within a dataset, test size, and seed, compare methods at the same label fraction. Their ordered partition fingerprints must match. Labeled subsets at different fractions are independently stratified and may not be nested.

- Fractions and test sizes must leave every class represented in the labeled training and test partitions. Datasets or budgets that fail this requirement stop with the dataset, fraction and seed in the error message.

- All methods use the same preprocessing fitted on labeled training rows. Unlabeled and test rows are transformed using that fitted preprocessor. Test rows never enter the training graph or pseudo-label pool.

- Fit time covers the learning strategy, including pseudo-labeling where applicable. Predict time covers one probability inference call and conversion to class labels by maximum probability. Model construction, preprocessing and scoring are outside these timings.

- Use a clean checkout, the saved package versions, the same checkpoint and a separate output directory for each rerun. Set the same thread limits and use the same hardware for performance comparisons. Compare metrics and partition fingerprints across repetitions, since wall-clock times vary.

### TabPFN comparison

Install the optional dependency in the environment used for the entire comparison:

```bash
python -m pip install -e ".[tabpfn]"
```

Set `TABPFN_V2_CHECKPOINT` to an absolute path to the official [`tabpfn-v2-classifier.ckpt`](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/tabpfn-v2-classifier.ckpt).
The benchmark uses this local file and records its SHA-256 in `model_params`. This configuration uses CPU inference with four estimators and the same input preprocessing as the classical models.

```bash
tabular-ssl-benchmark \
    --datasets-config tests/config/smoke/test_datasets.yaml \
    --benchmark-config tests/config/smoke/test_tabpfn_benchmark.yaml \
    --output-dir results/smoke-tabpfn
```

This Iris run checks that all seven configurations execute on the same
split. The full matrix uses `configs/benchmark.yaml`.

For an experimental comparison, predefine the datasets, label
budgets, seeds and hyperparameters before scoring, then compute paired
differences within each dataset, budget and seed. Compare each base
classifier's Self-Training result with its supervised reference to
measure the contribution of the unlabeled data. Use the same pairs to
compare classical SSL with TabPFN-based SSL.

## Development setup

The project requires Python 3.10 or newer. Continuous integration currently checks Python 3.10 and 3.12.

Create a virtual environment if you have not already created one:

```bash
python -m venv .venv
```

Activate it on Linux:

```bash
source .venv/bin/activate
```

Or on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the project and its development tools:

```bash
python -m pip install -e ".[dev]"
```

The development dependencies include pytest for automated tests, Ruff for static analysis, and build for package distribution checks.

## Continuous integration

The workflow in `.github/workflows/ci.yml` runs on pushes and pull requests.

Each run checks Python 3.10 and 3.12 independently. For each version, the workflow:

1. Installs the project and development dependencies.
2. Checks installed dependency consistency.
3. Runs Ruff and the unit and integration tests.
4. Checks the development CLI.
5. Builds the wheel and source distribution.
6. Installs the wheel in a separate clean virtual environment.
7. Checks dependency consistency in that environment.
8. Runs the installed CLI from outside the repository.

The separate wheel installation checks that CLI startup works with
the distributed package, without relying on the editable installation or the repository's working directory.

## Testing

Run test suite with:

```bash
python -m pytest -v
```

The automated suite uses synthetic data and mocked OpenML responses.
Real OpenML execution is checked separately using the smoke-test
configuration below.

### Real OpenML smoke test

Run a small end-to-end benchmark using Logistic Regression on Iris:

```bash
tabular-ssl-benchmark \
    --datasets-config tests/config/smoke/test_datasets.yaml \
    --benchmark-config tests/config/smoke/test_benchmark.yaml \
    --output-dir results/smoke-test
```

This command requires network access when the dataset is not already
cached. It is not executed by the CI workflow.

Check that the output directory contains:

- `config.json`
- `metadata.json`
- `results.jsonl`
- `results.csv`
