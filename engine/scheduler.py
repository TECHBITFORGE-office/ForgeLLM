"""Bound the two native thread pools and persist only matching profiles."""
from dataclasses import dataclass, replace, asdict
import hashlib
import json
from pathlib import Path
import psutil
from engine.hardware import identity
from backends.vulkan import devices

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Config:
    threads: int = psutil.cpu_count(False) or 1
    prompt_threads: int = psutil.cpu_count(False) or 1
    batch: int = 64
    micro: int = 32
    context: int = 512
    kv: str = "f16"
    reserve: int = 1024
    limit: int = 4768  # MiB, just under five decimal GB
    layers: int = 0
    speculate: bool = False
    compiled: bool = False
    truncate: bool = False
    cache_mib: int = 0

    def __post_init__(self):
        if not (1 <= self.threads <= psutil.cpu_count() and
                1 <= self.prompt_threads <= psutil.cpu_count() and
                8 <= self.micro <= self.batch <= self.context and
                self.reserve >= 256 and self.limit > 0 and self.layers >= -1 and
                0 <= self.cache_mib <= 64):
            raise ValueError("Invalid threads, memory budget, GPU layers or batch sizes")


def profile(meta, cfg):
    # Include file modification time to invalidate replaced weights cheaply.
    key = [identity(), devices(), meta["path"], meta["bytes"], Path(meta["path"]).stat().st_mtime_ns,
           cfg.context, cfg.kv, cfg.reserve, cfg.limit]
    tag = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:20]
    return ROOT / "configs" / (tag + ".json")


def select(meta, cfg):
    path = profile(meta, cfg)
    if not path.exists():
        return cfg
    saved = json.loads(path.read_text())
    return replace(cfg, **{k: saved[k] for k in
                           ("threads", "prompt_threads", "batch", "micro", "layers", "speculate",
                            "compiled") if k in saved})


def save(meta, cfg):
    path = profile(meta, cfg)
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(cfg), indent=2))
    tmp.replace(path)
