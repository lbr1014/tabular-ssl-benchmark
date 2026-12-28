"""Check catalogue identity before loading data or training any models."""

from dataclasses import replace

import pytest

from config.loader import load_dataset_configs
from config.matrix import generate_experiment_matrix
from config.models import BenchmarkConfig, DatasetConfig, SSLMethodConfig


def test_aliases_cannot_inflate_the_dataset_count(tmp_path):
    path = tmp_path / "duplicate.yaml"
    path.write_text(
        "datasets:\n  - {name: iris, openml_id: 61}\n  - {name: alias, openml_id: 61}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate active OpenML ID 61"):
        load_dataset_configs(path)
    config = BenchmarkConfig(
        models=("logistic_regression",), ssl_methods=(SSLMethodConfig("supervised"),),
        label_fractions=(0.2,), seeds=(1,),
    )
    iris = DatasetConfig("iris", 61)
    alias = replace(iris, name="alias")
    with pytest.raises(ValueError, match="OpenML ID"):
        generate_experiment_matrix((iris, alias), config)
    assert len(generate_experiment_matrix((iris, replace(alias, enabled=False)), config)) == 1
