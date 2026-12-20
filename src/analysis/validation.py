"""Consistency checks for benchmark records before aggregation."""

import math
import re
from typing import Any


def validate_run_metadata(records: list[dict[str, Any]]) -> None:
    """Check split counts and the recorded TabPFN v2 identity within one run."""
    sizes = {}
    checkpoint = None
    for row in records:
        experiment = row["experiment_id"]
        counts = [row.get(k) for k in ("n_train", "n_test", "n_labeled", "n_unlabeled")]
        if any(type(n) is not int or n < 0 for n in counts):
            raise ValueError(f"Invalid sample counts: {experiment}")
        train, test, labeled, unlabeled = counts
        total = train + test
        # train_test_split rounds float test sizes up and train sizes down.
        if (
            not test
            or not labeled
            or test != math.ceil(total * row["test_size"])
            or labeled != math.floor(train * row["label_fraction"])
            or labeled + unlabeled != train
        ):
            raise ValueError(f"Inconsistent split sizes: {experiment}")
        if sizes.setdefault(row["dataset_name"], total) != total:
            raise ValueError(f"Inconsistent dataset size: {experiment}")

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
