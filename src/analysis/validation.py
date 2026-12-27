"""Consistency checks for benchmark records before aggregation."""

import math
import re
from typing import Any

from utils.partitions import fingerprint, validate_fold


def _validate_coverage(row: dict[str, Any]) -> None:
    covered = row.get("n_unlabeled_covered")
    coverage = row.get("ssl_coverage")
    total = row["n_unlabeled"]
    if row["ssl_method"] == "supervised":
        valid = covered is None and coverage is None
    elif type(covered) is not int or not 0 <= covered <= total:
        valid = False
    elif total:
        valid = (
            type(coverage) in (float, int)
            and 0 <= coverage <= 1
            and math.isclose(coverage, covered / total)
        )
    else:
        valid = coverage is None
    if not valid:
        raise ValueError(f"Inconsistent SSL coverage: {row['experiment_id']}")


def _validate_trace(row: dict[str, Any]) -> None:
    trace = row.get("self_training_trace")
    if row["ssl_method"] != "self_training" and trace is None:
        return
    counts = trace.get("accepted") if isinstance(trace, dict) else None
    total = row["n_unlabeled"]
    if (
        row["ssl_method"] != "self_training"
        or not isinstance(counts, list)
        or bool(total) != bool(counts)
        or len(counts) > row["ssl_params"]["max_iterations"]
        or any(type(n) is not int or n < 0 for n in counts)
        or 0 in counts[:-1]
        or sum(counts) != row["n_unlabeled_covered"]
        or (counts and sum(counts[:-1]) >= total)
    ):
        raise ValueError(f"Invalid Self-Training trace: {row['experiment_id']}")
    if not total:
        reason = "no_unlabeled"
    elif sum(counts) == total:
        reason = "all_labeled"
    elif counts[-1] == 0:
        reason = "below_threshold"
    elif len(counts) == row["ssl_params"]["max_iterations"]:
        reason = "max_iterations"
    else:
        raise ValueError(f"Premature Self-Training stop: {row['experiment_id']}")
    if trace.get("stop_reason") != reason:
        raise ValueError(f"Invalid Self-Training stop reason: {row['experiment_id']}")


def validate_run_metadata(
    records: list[dict[str, Any]], *, require_cv_indices: bool = False
) -> None:
    """Check split sizes, coverage, dataset versions and TabPFN v2 identity."""
    sizes = {}
    sources = {}
    cv_tests = {}
    test_rows = {}
    has_traces = any("self_training_trace" in r for r in records)
    has_coverage = require_cv_indices or any(
        "n_unlabeled_covered" in r or "ssl_coverage" in r for r in records
    )
    checkpoint = None
    for row in records:
        experiment = row["experiment_id"]
        counts = [row.get(k) for k in ("n_train", "n_test", "n_labeled", "n_unlabeled")]
        if any(type(n) is not int or n < 0 for n in counts):
            raise ValueError(f"Invalid sample counts: {experiment}")
        train, test, labeled, unlabeled = counts
        total = train + test
        folds = row.get("cv_folds")
        grouped = row.get("cv_group_duplicates", False)
        validate_fold(row["test_size"], folds, row.get("fold"), grouped)
        if folds is not None:
            fold = row["fold"]
            quotient, remainder = divmod(total, folds)
            expected_test = quotient + int(fold <= remainder)
            key = (row["dataset_name"], row["seed"], folds)
            tests = cv_tests.setdefault(key, {})
            digest = row["split_sha256"]["test"]
            if tests.setdefault(fold, digest) != digest:
                raise ValueError(f"Inconsistent test fold: {experiment}")
            if require_cv_indices:
                indices = row.get("cv_test_indices")
                if (
                    not isinstance(indices, list)
                    or len(indices) != test
                    or any(type(i) is not int or not 0 <= i < total for i in indices)
                    or fingerprint(indices) != digest
                ):
                    raise ValueError(f"Invalid CV test indices: {experiment}")
                test_rows.setdefault(key, {})[fold] = indices
        else:
            expected_test = math.ceil(total * row["test_size"])
        # train_test_split rounds float test sizes up and train sizes down.
        if (
            not test
            or not labeled
            or (not grouped and test != expected_test)
            or labeled != math.floor(train * row["label_fraction"])
            or labeled + unlabeled != train
        ):
            raise ValueError(f"Inconsistent split sizes: {experiment}")
        if sizes.setdefault(row["dataset_name"], total) != total:
            raise ValueError(f"Inconsistent dataset size: {experiment}")
        source = tuple(row.get(field) for field in (
            "dataset_source", "dataset_source_id", "dataset_source_version", "dataset_checksum"
        ))
        if sources.setdefault(row["dataset_name"], source) != source:
            raise ValueError(f"Inconsistent dataset version or checksum: {experiment}")
        if has_coverage:
            _validate_coverage(row)
        if has_traces:
            _validate_trace(row)

        if row["model_name"] == "tabpfn_v2":
            params = row.get("model_params")
            digest = (
                params.get("checkpoint_sha256") if isinstance(params, dict) else None
            )
            if not isinstance(digest, str) or not re.fullmatch(
                r"[a-fA-F0-9]{64}", digest
            ):
                raise ValueError(f"Invalid TabPFN v2 checkpoint SHA-256: {experiment}")
            if checkpoint is None:
                checkpoint = digest.lower()
            elif checkpoint != digest.lower():
                raise ValueError(f"Mismatched TabPFN v2 checkpoint: {experiment}")
    for key, tests in cv_tests.items():
        dataset, seed, folds = key
        if len(set(tests.values())) != folds:
            raise ValueError(f"Missing or repeated test folds for {dataset}, seed={seed}.")
        if require_cv_indices:
            # Grouped test sizes may vary. Every row must occur exactly once.
            indices = [i for fold in test_rows[key].values() for i in fold]
            if len(indices) != sizes[dataset] or len(set(indices)) != sizes[dataset]:
                raise ValueError(f"Overlapping CV test folds for {dataset}, seed={seed}.")
