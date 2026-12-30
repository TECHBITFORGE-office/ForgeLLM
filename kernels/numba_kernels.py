"""Experimental kernels. Import only for calibration or a verified profile."""
from statistics import median
from time import perf_counter_ns
import numpy as np
from numba import njit
from engine.speculative import propose


@njit(cache=True, nogil=True)
def suffix(x, count):
    # Scan backwards in compiled code, skipping most positions after one
    # integer comparison. The returned slice shares the input allocation.
    end = len(x)
    if end >= 4 and count > 0:
        for n in range(min(6, end-1), 1, -1):
            for j in range(end-1, n-1, -1):
                for k in range(1, n+1):
                    if x[j-k] != x[end-k]:
                        break
                else:
                    return x[j:min(end, j+count)]
    return x[:0]


def lookup(x, count):
    return suffix(x, count).tolist()


@njit(cache=True, nogil=True, fastmath=False)
def affine(x, scale, bias, out):
    # Independent contiguous elements allow LLVM vectorization. Fuse the
    # two passes while preserving float32 rounding and caller-owned storage.
    for i in range(x.size):
        out[i] = x[i]*scale + bias


def calibrate():
    rng = np.random.default_rng(8)
    x = rng.standard_normal(152064, dtype=np.float32)
    a, b = np.float32(.75), np.float32(.3)
    out = np.empty_like(x)
    ref = np.empty_like(x)
    history = rng.integers(0, 256, 512, dtype=np.int32)
    history[-5:] = history[12:17]

    def numpy_affine():
        np.multiply(x, a, out=ref)
        np.add(ref, b, out=ref)

    def timing(fn):
        fn()  # exclude compilation and first-touch faults
        samples = []
        for _ in range(7):
            start = perf_counter_ns()
            for _ in range(50):
                fn()
            samples.append((perf_counter_ns()-start)/50)
        return median(samples)

    numpy_affine()
    affine(x, a, b, out)
    np.testing.assert_array_equal(ref, out)
    for n in range(1, 130):
        seq = rng.integers(0, 4, n, dtype=np.int32)
        if lookup(seq, 4) != propose(seq, 4):
            raise ArithmeticError("Suffix mismatch")
    return dict(numpy_affine_ns=timing(numpy_affine),
                numba_affine_ns=timing(lambda: affine(x, a, b, out)),
                numpy_lookup_ns=timing(lambda: propose(history, 4)),
                numba_lookup_ns=timing(lambda: lookup(history, 4)))
