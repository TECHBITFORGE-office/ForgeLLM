"""Separate persistent hardware identity from changing system load."""
import platform
import os
import numpy as np
import psutil
from backends import cpu, vulkan


def identity():
    name = platform.processor()
    if platform.system()=="Linux":
        with open("/proc/cpuinfo",encoding="utf8") as cpu:
            name = next((line.partition(":")[2].strip() for line in cpu
                         if line.startswith("model name")),name)
    if platform.system() == "Windows":
        import winreg as reg
        with reg.OpenKey(reg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            name = reg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return dict(cpu=name, arch=platform.machine(), physical=psutil.cpu_count(False) or 1,
                logical=psutil.cpu_count(), ram=psutil.virtual_memory().total,
                native=[k for k,v in np._core._multiarray_umath.__cpu_features__.items() if v],
                binding={"0":"Forge CPU 1.0","1":"Forge CPU 1.0 SIMD-scales",
                         "3":"Forge CPU AVX2 dynamic",
                         "2":"Forge CPU 1.0 AVX2 tile"}.get(os.getenv("FORGE_FAST"),
                                                            "Forge CPU 1.1 AVX2 tile"))


def detect():
    info = identity()
    ram = psutil.virtual_memory()
    rates, reads = cpu.bandwidth()
    # File-size proxy for one dense weight pass. Sizes from HF tree metadata:
    # bartowski/Qwen2.5-Coder-7B-Instruct-GGUF, except official Qwen Q3_K_M.
    sizes = dict(Q2_K=3015940896, IQ3_M=3574012704, Q3_K_M=3808391104,
                 Q4_0=4444121888, Q4_K_M=4683074336)
    return dict(**info, available=ram.available, pressure_pct=ram.percent,
                vulkan_devices=vulkan.devices(), inference_backend="Forge CPU AVX2",
                copy_GB_s=rates, read_GB_s=reads, file_bytes=sizes,
                dense_estimate_tps={k: round(max(reads.values())*1e9/v, 2)
                                                     for k, v in sizes.items()},
                recommended=dict(threads=info["physical"], context=512, batch=64,
                                 kv="f16", backend="cpu", model_budget_MiB=max(
                                     0, ram.available // 2**20 - 1024 - 512)))
