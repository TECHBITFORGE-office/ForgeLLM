"""Measure read + write traffic over arrays larger than the laptop's L3."""
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from time import perf_counter
import numpy as np
import psutil


def bandwidth():
    if psutil.virtual_memory().available < 512 * 2**20:
        raise MemoryError("Bandwidth test needs 512 MiB available")
    src = np.ones(64 * 2**20, dtype=np.uint8)
    dst = np.empty_like(src)
    rates, reads = {}, {}
    for n in sorted({1, min(2, psutil.cpu_count()), psutil.cpu_count(False) or 1}):
        parts = list(zip(np.array_split(dst, n), np.array_split(src, n)))
        with ThreadPoolExecutor(n) as pool:
            samples = []
            for _ in range(8):
                start = perf_counter()
                jobs = [pool.submit(np.copyto, a, b) for a, b in parts]
                for j in jobs:
                    j.result()
                samples.append(2 * src.nbytes / (perf_counter() - start) / 1e9)
            rates[n] = round(median(samples[1:]), 3)
            # A distinct read-only reduction better approximates streaming
            # quantized weights; it still includes SIMD and dispatch costs.
            samples.clear()
            for _ in range(12):
                start = perf_counter()
                jobs = [pool.submit(np.max, b) for _, b in parts]
                for j in jobs:
                    j.result()
                samples.append(src.nbytes / (perf_counter()-start) / 1e9)
            reads[n] = round(median(samples[1:]), 3)
    return rates, reads
