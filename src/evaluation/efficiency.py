"""Measure process memory during fitting and prediction."""

from contextlib import contextmanager
from threading import Event, Thread
from types import SimpleNamespace

import psutil


@contextmanager
def measure_resources(device: str):
    """Sample peak process RSS and track peak allocated PyTorch CUDA memory."""
    process = psutil.Process()
    usage = SimpleNamespace(
        peak_ram_bytes=process.memory_info().rss, peak_gpu_bytes=None
    )
    if device.startswith("cuda"):
        from torch import cuda

        def synchronize():
            cuda.synchronize(device)

        synchronize()
        cuda.reset_peak_memory_stats(device)
    else:

        def synchronize():
            pass

    finished = Event()

    def sample_ram():
        while not finished.wait(0.01):
            usage.peak_ram_bytes = max(usage.peak_ram_bytes, process.memory_info().rss)

    sampler = Thread(target=sample_ram, daemon=True)
    sampler.start()
    try:
        yield usage, synchronize
    finally:
        finished.set()
        sampler.join()
        usage.peak_ram_bytes = max(usage.peak_ram_bytes, process.memory_info().rss)
        if device.startswith("cuda"):
            usage.peak_gpu_bytes = cuda.max_memory_allocated(device)
