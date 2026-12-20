# Tabular SSL Benchmark

## Objective

Compare semi-supervised methods with the tabular foundation model TabPFN v2 on reproducible splits with limited labeled data. The default experiment evaluates Logistic Regression, Random Forest, and TabPFN v2 both supervised and with Self-Training, plus standalone Label Spreading.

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
python -m pip install -e ".[dev,tabpfn]"
```

The default experiment requires `TABPFN_V2_CHECKPOINT` to point to the absolute path of your local `tabpfn-v2-classifier.ckpt`.

## Running the benchmark

Run from the repository root with the virtual environment active.

`configs/datasets.yaml` defines the dataset catalogue using OpenML IDs.
Datasets are automatically downloaded when missing from the local cache.

The benchmark includes seven OpenML datasets:

- Iris
- Breast Cancer Wisconsin
- Diabetes
- German Credit
- Tic-Tac-Toe
- Blood Transfusion
- Vehicle

`configs/benchmark.yaml` defines the classifiers, semi-supervised
learning methods, labeled fractions, random seeds, and test split.

The complete experimental configuration consists of:

- 7 datasets.
- 7 model/strategy combinations.
- 5 labeled data fractions.
- 5 random seeds.
- A 20% held-out test split.

This results in **1,225 experiments**.

Logistic Regression, Random Forest, and Label Spreading run on CPU.
TabPFN v2 automatically uses CUDA when available and falls back
to CPU when necessary.

Before running the benchmark, configure the local TabPFN checkpoint
and dataset cache in PowerShell:

```powershell
$env:TABPFN_V2_CHECKPOINT = (Resolve-Path '.venv/tabpfn-v2-classifier.ckpt').Path
$env:SCIKIT_LEARN_DATA = Join-Path (Get-Location) 'data/cache'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
```

### Pilot experiment

A reduced configuration is available to validate the experimental
pipeline before executing the complete benchmark.

It runs 49 experiments across all seven datasets using one labeled
fraction and one random seed.

```powershell
tabular-ssl-benchmark --datasets-config configs/datasets.yaml --benchmark-config tests/config/smoke/test_tabpfn_benchmark.yaml --output-dir results/v1-pilot
```

### Full experiment

Run the complete benchmark using the default configuration:

```bash
tabular-ssl-benchmark --datasets-config configs/datasets.yaml --benchmark-config configs/benchmark.yaml --output-dir results/my-run
```

### Running with TabPFN and CUDA

After installing the TabPFN extra, install a CUDA-enabled PyTorch build compatible with your NVIDIA driver. Check CUDA availability in the same environment. For example, in PowerShell with a local checkpoint under `.venv`:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
$env:TABPFN_V2_CHECKPOINT = (Resolve-Path .venv/tabpfn-v2-classifier.ckpt).Path
tabular-ssl-benchmark --datasets-config configs/datasets.yaml --benchmark-config configs/benchmark.yaml --output-dir results/with-tabpfn
```

TabPFN uses `TABPFN_V2_DEVICE=auto` by default for supervised learning and Self-Training. It selects `cuda:0` when available and CPU otherwise. If CUDA runs out of memory, the benchmark warns and retries that experiment on CPU. Timings and memory measurements cover the successful attempt. Set `TABPFN_V2_DEVICE` to `cpu`, `cuda` or `cuda:<index>` to require a specific device. Explicit CUDA requests fail if unavailable. Check `execution_device` and `peak_gpu_bytes` in each result's metadata.

After the benchmark completes, the directory contains the configuration and run metadata alongside `results.csv` and `results.jsonl`. Pass that directory to the analysis script.

```bash
python scripts/analyse_results.py results/my-run
```

### Evaluation

- **Predictive performance and calibration.** `comparison.csv` includes the mean
  macro F1 rank, macro F1, AUPRC (average precision), ROC-AUC, Brier, ECE and NLL.
  AUPRC and ROC-AUC use macro one-vs-rest for multiclass tasks. Means are
  computed across seeds within each dataset, then across equally weighted datasets.
- **Ranks.** Ties receive the average rank in both CSV reports. At 100% labels,
  Self-Training uses the same training data as its supervised counterpart.
  When both are present, only the supervised entry counts toward ranks, wins
  and gaps to the best score. The corresponding Self-Training fields are
  blank. Both scores remain available for learning curves and AULC.
- **Fully labeled reference.** Both CSV reports identify the reference in
  `full_label_reference`. Supervised and Self-Training runs use the same
  supervised classifier trained with all training labels. Label Spreading
  uses its fully labeled graph. `f1_delta_vs_full` in `dataset_comparison.csv`
  subtracts the reference macro F1 on the same dataset, seed and test split
  before averaging over seeds. `mean_f1_delta_vs_full` in `comparison.csv`
  averages these differences over datasets. Multiply by 100 for percentage
  points. Missing references leave these fields empty.
- **SSL gain and coverage.** ΔSSL is the paired change in macro F1. Self-Training
  uses the same supervised classifier at the same label fraction. Label
  Spreading has no matching supervised classifier in this benchmark, so its
  same-budget gain is undefined. Use its fully labeled graph reference to
  measure the effect of reducing labels. Coverage is the share of unlabeled
  training rows accepted as pseudo-labels or reached by label propagation.
  Coverage is undefined for supervised runs and fully labeled training splits.
  `paired_f1_labels_*_test_*.png` shows each dataset's mean paired change and
  the equally weighted mean across datasets for each paired Self-Training strategy.
  Runs with multiple label fractions also produce a curve and
  `learning_curve_auc.csv`. AULC is the trapezoidal area under the macro F1 curve
  divided by the span of the tested label fractions.
- **Efficiency.** `execution_device` lists all recorded devices for the strategy
  at each label fraction. If CUDA falls back to CPU, the reported times may
  combine devices. The report includes fit and prediction time, sampled peak
  process RAM (RSS), and peak memory allocated by PyTorch on CUDA.
  GPU memory is blank for CPU runs.
- **Meta-analysis.** The comparison figure combines ranking, runtime, and
  paired gains. `dataset_comparison.csv` identifies where each strategy wins
  or ties, shows the gap to the best score, and includes the training size and,
  when available, the number of classes and minority-class share.
  Figures are exported as PNG and vector PDF. In the paired difference plot,
  the bar shows the range of means after dropping one dataset at a time.
  The runtime panel highlights the Pareto frontier for higher macro F1 and
  lower total runtime.

Existing runs retain their recorded metrics. AUPRC, coverage, and memory require
a new benchmark run if the original run did not record them.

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
