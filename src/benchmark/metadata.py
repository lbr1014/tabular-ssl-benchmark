"""Metadata utilities for reproducible benchmark runs.
This module provides functionality to capture and serialize metadata describing a complete 
benchmark execution, including the creation timestamp, Python version, platform information, 
Git commit SHA, and the number of experiments executed."""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from importlib.metadata import distributions
from pathlib import Path
import hashlib
import os
import platform
import subprocess
from typing import Any


@dataclass(frozen=True)
class BenchmarkRunMetadata:
    """Metadata describing a complete benchmark execution."""

    created_at: str
    python_version: str
    platform: str
    git_commit: str | None
    n_experiments: int
    package_versions: dict[str, str] = field(default_factory=dict)
    git_dirty: bool | None = None
    thread_environment: dict[str, str] = field(default_factory=dict)

    source_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert benchmark run metadata to a serializable dictionary.
        
        Returns:
            dict[str, Any]: Dictionary representation of the metadata.
        """
        record = asdict(self)
        if self.source_sha256 is None:
            record.pop("source_sha256")
        return record
    
def source_fingerprint() -> str:
    """Identify the installed benchmark Python sources, including uncommitted edits."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for package in ("analysis", "benchmark", "config", "datasets", "evaluation",
                    "models", "ssl_methods", "utils"):
        for path in sorted((root / package).rglob("*.py")):
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())
    return digest.hexdigest()


def create_run_metadata(
    *,
    n_experiments: int,
) -> BenchmarkRunMetadata:
    """Create metadata describing a benchmark execution.

    Args:
        n_experiments (int): Number of experiments in the benchmark run.

    Returns:
        BenchmarkRunMetadata: Metadata describing the execution.
    """
    if n_experiments < 0:
        raise ValueError(
            "n_experiments must be non-negative."
        )

    return BenchmarkRunMetadata(
        created_at=datetime.now(timezone.utc).isoformat(),
        python_version=platform.python_version(),
        platform=platform.platform(),
        git_commit=_get_git_commit(),
        n_experiments=n_experiments,
        package_versions=dict(sorted(
            (distribution.metadata["Name"], distribution.version)
            for distribution in distributions()
            if distribution.metadata["Name"]
        )),
        git_dirty=_get_git_dirty(),
        source_sha256=source_fingerprint(),
        thread_environment={
            name: os.environ[name]
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
            if name in os.environ
        },
    )
    
def _get_git_commit() -> str | None:
    """Return the current Git commit SHA when available.
    
    Returns:
        str | None: Current Git commit SHA or None if unavailable.
    """
    return _run_git("rev-parse", "HEAD")


def _get_git_dirty() -> bool | None:
    """Report uncommitted changes in the benchmark source checkout."""
    status = _run_git(
        "status", "--porcelain", "--untracked-files=normal",
    )
    return None if status is None else bool(status)


def _run_git(*args: str) -> str | None:
    """Read Git metadata from the source checkout when available."""
    source_root = Path(__file__).resolve().parents[2]
    if not (source_root / ".git").exists():
        return None

    try:
        result = subprocess.run(
            ["git", "--no-optional-locks", *args],
            cwd=source_root,
            capture_output=True,
            text=True,
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None

    return result.stdout.strip()