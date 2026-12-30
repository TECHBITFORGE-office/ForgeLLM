"""Budget resident weights, cache and scratch before calling native code."""
import ctypes as c
from math import ceil
import sys
import weakref
import time
import psutil

MiB = 2**20
process = psutil.Process()


def estimate(meta, cfg):
    # Each packed key block includes its own FP16 scale.
    block, size = {"f16": (1, 2), "q8_0": (32, 34), "q4_0": (32, 18)}[cfg.kv]
    row = ((meta["key_dim"] * meta["kv_heads"] + block - 1) // block * size
           + meta["value_dim"] * meta["kv_heads"] * 2)
    kv = row * cfg.context * meta["layers"]
    # Forge keeps exactly five output rows. The remaining scratch mirrors
    # Model's activation buffers, RoPE table, BPE dictionaries and heap slack.
    d, f = meta.get("hidden",4096), meta.get("ff",18944)
    width = meta["kv_heads"]*meta["key_dim"]
    activations = cfg.micro*(4*(3*d+2*width+2*f)+292*((f+255)//256))
    scratch = (48*MiB + meta["vocab"]*(5*4+768) + activations
               + 4*cfg.context*(meta["key_dim"]+1))
    # Count offloaded weights again conservatively: shared GPU memory may
    # coexist with mapped source pages while the driver uploads buffers.
    fraction = 1 if cfg.layers < 0 else min(1, cfg.layers / meta["layers"])
    gpu = int(fraction * meta["bytes"])
    # The custom mmap decoder indexes only the requested embedding rows.
    # Bound their page footprint for one full context (including unaligned
    # starts), plus metadata and read-ahead. Tied output embeddings count
    # in dense_pass_bytes and therefore receive no discount.
    dense = meta.get("dense_pass_bytes",meta["bytes"])
    resident = min(meta["bytes"], dense+32*MiB+cfg.context*(4*d+8192))
    need = resident + kv + scratch + gpu + cfg.cache_mib*MiB
    vm = psutil.virtual_memory()
    rss = process.memory_info().rss
    return dict(weights=meta["bytes"], resident_weights=resident, kv=kv, scratch=scratch,
                gpu_extra=gpu, prompt_cache=cfg.cache_mib*MiB,
                estimated_process=rss+need, available=vm.available,
                required_available=need+cfg.reserve*MiB,
                allowed=need+cfg.reserve*MiB <= vm.available and rss+need <= cfg.limit*MiB)


def admit(meta, cfg):
    if cfg.context > meta["context"]:
        raise ValueError("Context exceeds training length")
    report = estimate(meta, cfg)
    if not report["allowed"]:
        # Report the two independent limits separately. Increasing the process
        # limit cannot make more physical memory available to Windows.
        reasons = []
        missing = report["required_available"] - report["available"]
        if missing > 0:
            reasons.append(f"Need {ceil(missing/MiB)} MiB more available RAM "
                           f"({report['available']//MiB} MiB available; "
                           f"{ceil(report['required_available']/MiB)} MiB needed "
                           f"including a {cfg.reserve} MiB reserve).")
            if report["resident_weights"] > report["available"]:
                reasons.append(f"Weights alone need {ceil(report['resident_weights']/MiB)} MiB. "
                               "Free RAM or choose a smaller GGUF.")
        if report["estimated_process"] > cfg.limit*MiB:
            reasons.append(f"Estimated process size {ceil(report['estimated_process']/MiB)} MiB "
                           f"exceeds the {cfg.limit} MiB process limit.")
        raise MemoryError("Load refused. " + " ".join(reasons))


def page_faults():
    if sys.platform != "win32":
        return psutil.swap_memory().sin // 4096
    # GetPerformanceInfo exposes commit, not page-ins. Use process page faults
    # (soft + hard) as a pressure indicator, never as a disk transfer count.
    return getattr(process.memory_info(), "num_page_faults", 0)


class Paging:
    """Optional read-only PDH counter for actual system hard-fault I/O."""
    class Value(c.Structure):
        _fields_ = [("status", c.c_uint32), ("value", c.c_double)]

    def __init__(self):
        self.ready = False
        if sys.platform != "win32":
            return
        try:
            self.dll = c.WinDLL("pdh.dll")
            self.query, self.counter = c.c_void_p(), c.c_void_p()
            if self.dll.PdhOpenQueryW(None, 0, c.byref(self.query)):
                return
            weakref.finalize(self, self.dll.PdhCloseQuery, self.query)
            if self.dll.PdhAddEnglishCounterW(self.query, r"\Memory\Page Reads/sec",
                                             0, c.byref(self.counter)):
                return
            self.ready = not self.dll.PdhCollectQueryData(self.query)
        except (OSError, AttributeError):
            return

    def rate(self):
        if not self.ready or self.dll.PdhCollectQueryData(self.query):
            return None
        value = self.Value()
        # PDH_FMT_DOUBLE = 0x200; both VALID_DATA and NEW_DATA are usable.
        code = self.dll.PdhGetFormattedCounterValue(self.counter, 0x200, None, c.byref(value))
        return value.value if not code and value.status in (0, 1) else None


class Monitor:
    """Sample at bounded frequency, including during long prompt batches."""
    def __init__(self, cfg, paging=None):
        self.cfg = cfg
        self.paging = paging
        self.hard_reads = None
        self.last = time.perf_counter()
        self.faults = page_faults()
        self.peak = process.memory_info().rss
        self.pressure = self.fault_rate = self.streak = 0

    def check(self, force=False):
        now = time.perf_counter()
        dt = now - self.last
        if not force and dt < .15:
            return
        vm = psutil.virtual_memory()
        self.peak = max(self.peak, process.memory_info().rss)
        self.pressure = max(self.pressure, vm.percent)
        if dt >= .15:
            faults = page_faults()
            rate = (faults-self.faults)/dt
            self.fault_rate = max(self.fault_rate, rate)
            reads = self.paging.rate() if self.paging else None
            if reads is not None:
                self.hard_reads = max(self.hard_reads or 0, reads)
            heavy = reads > 100 if reads is not None else rate > 1000
            self.streak = self.streak+1 if heavy and vm.percent > 90 else 0
            self.last, self.faults = now, faults
        if (vm.available < self.cfg.reserve*MiB or self.peak > self.cfg.limit*MiB
                or self.streak >= 3):
            raise MemoryError("Stopped: memory reserve, process limit or sustained fault pressure")
