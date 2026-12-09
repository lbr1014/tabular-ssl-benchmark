# Tabular SSL Benchmark

## Objective

Compare supervised learning, Self-Training, and Label Spreading on tabular classification tasks with limited labeled data. The benchmark uses reproducible splits and supports Logistic Regression, Random Forest, and optional TabPFN v2.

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

Clone the repository and create a virtual environment with Python 3.10 or newer.

```bash
git clone <repository-url>
cd tabular-ssl-benchmark

python -m venv .venv
```

Activate it with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Install the project and test dependencies.

```bash
python -m pip install -e ".[dev]"
```

For TabPFN v2, install `python -m pip install -e ".[tabpfn]"` and set `TABPFN_V2_CHECKPOINT` to the absolute path of your local `tabpfn-v2-classifier.ckpt`.

## Running the benchmark

Run from the repository root with the virtual environment active. `configs/datasets.yaml` selects datasets by OpenML ID. The benchmark downloads them if they are missing from the local cache. `configs/benchmark.yaml` defines the models, SSL methods, labeled fractions, seeds, and held-out test fraction. The default configuration uses Logistic Regression, Random Forest, and Label Spreading. To include TabPFN v2, complete the optional installation and add `tabpfn_v2` to the `models` list.

```bash
tabular-ssl-benchmark --datasets-config configs/datasets.yaml --benchmark-config configs/benchmark.yaml --output-dir results/my-run
```

After the benchmark completes, the directory contains the configuration and run metadata alongside `results.csv` and `results.jsonl`. Pass that directory to the analysis script.

```bash
python scripts/analyse_results.py results/my-run
```

The analysis writes `comparison.csv` with the mean macro F1 rank across datasets and plots for ranking, runtime, and paired Self-Training gains where available. Runs with multiple label fractions also produce a label-efficiency curve.

## Testing

Run the automated tests.

```bash
python -m pytest -q
```

Use the smoke configuration for a quick end-to-end check on Iris.

```bash
tabular-ssl-benchmark --datasets-config tests/config/smoke/test_datasets.yaml --benchmark-config tests/config/smoke/test_ssl_benchmark.yaml --output-dir results/smoke-analysis
python scripts/analyse_results.py results/smoke-analysis
```

## Output artifacts

Each persisted benchmark run generates the following artifacts in ```results/my-run/```:

- ```config.json```: contains the validated effective configuration used by the benchmark.
- ```metadata.json```: records the UTC creation time, Python and installed package versions, execution platform, configured thread limits, Git commit, working-tree status and number of experiments.
- ```results.jsonl```: stores one serialized record per experiment.
- ```results.csv```: provides the same experiment results in tabular form for subsequent statistical analysis.

Results preserve the learning strategy name and its effective parameters. For standalone experiments, `model_name` is stored as `null` in JSONL and as an empty cell in CSV. Their identifiers contain `__model-standalone__`. Supervised and standalone results share the same output columns.

Each result includes the fitted classifier parameters, the OpenML dataset ID and version, its source checksum when supplied by OpenML, and SHA-256 fingerprints of the ordered labeled, unlabeled, and test row indices.
