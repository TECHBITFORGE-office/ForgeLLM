"""Fixed greedy workloads. Keep raw observations for audit and repeatability."""
from dataclasses import asdict
from statistics import median
from time import perf_counter, time_ns
import json
import psutil
from engine.inference import Engine
from engine.memory_manager import process, MiB
from engine.scheduler import ROOT
from engine.hardware import identity

PROMPT = ("Once upon a time, there was a little girl named Lily. She loved to play "
          "outside in the park. One day, she saw a little bird in a tree. "
          "The bird was very small. ")*2 + "Once upon a time"


def trial(engine, length, prompt=PROMPT, reuse=False):
    # Cold KV every time; weights are warmed separately. Process CPU seconds
    # normalized to the whole machine, so a busy core on 8 threads is 12.5%.
    if not reuse:
        engine.reset()
    before = process.cpu_times()
    start = perf_counter()
    # Pin the mode during isolated trials; the live adaptive guard would
    # otherwise mix plain and speculative batches in the same measurement.
    text = "".join(engine.stream(prompt, length, 0, seed=42, speculative=engine.cfg.speculate))
    elapsed = perf_counter()-start
    after = process.cpu_times()
    mon = engine.monitor
    return dict(**engine.stats, elapsed_s=elapsed, text=text, tokens=engine.tokens,
                cpu_pct=100*(after.user+after.system-before.user-before.system)
                /elapsed/psutil.cpu_count(), peak_rss_MiB=mon.peak/MiB,
                pressure_pct=mon.pressure, peak_faults_s=mon.fault_rate,
                system_page_reads_s=mon.hard_reads)


def measure(meta, cfg, repeats, length, reuse=False):
    if repeats < 3 or length < 2:
        raise ValueError("Use >=3 repetitions and >=2 generated tokens")
    engine = Engine(meta, cfg)
    try:
        trial(engine, length)
        runs = [trial(engine, length, reuse=reuse) for _ in range(repeats)]
        metrics = {k: median(r[k] for r in runs) for k in runs[0]
                   if all(isinstance(r.get(k), (float, int)) for r in runs)}
        return dict(config=asdict(engine.cfg), load_s=engine.load_s, median=metrics, warm_prefix=reuse,
                    peak_rss_MiB=max(r["peak_rss_MiB"] for r in runs), runs=runs,
                    complete=all(len(r["tokens"]) == length for r in runs))
    finally:
        engine.close()


def store(meta, rows, **extra):
    folder = ROOT / "benchmark/results"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{time_ns()}.json"
    path.write_text(json.dumps(dict(hardware=identity(), model=meta, prompt=PROMPT,
                                    trials=rows, **extra), indent=2), encoding="utf8")
    return path


def compare(models, cfg, repeats, length):
    # Compare held-out target likelihood in bits/byte across tokenizers.
    # Each row scores the next observed token before feeding it to the KV.
    import numpy as np
    from backends.native import decode
    results = []
    passage = "A small bird flew over the garden. It landed on a branch and sang."
    for meta in models:
        row = measure(meta, cfg, repeats, length)
        e = Engine(meta, cfg)
        try:
            # Use a fixed conditioning string so the first byte of the passage
            # is scored even for models whose tokenizer does not add BOS.
            context = e.model.tokenize(b"Continue the story:\n")
            for i in range(0, len(context)-1, cfg.batch):
                decode(e.model, context[i:min(i+cfg.batch, len(context)-1)])
            ids = context[-1:]+e.model.tokenize(passage.encode(), add_bos=False)
            loss = 0.
            for token, target in zip(ids, ids[1:]):
                decode(e.model, [token])
                logits = e.model.logits[0]
                loss += np.logaddexp.reduce(logits.astype(np.float64))-logits[target]
            row.update(model=meta, bits_per_byte=loss/np.log(2)/len(passage.encode()),
                       scored_tokens=len(ids)-1)
            results.append(row)
        finally:
            e.close()
    return store(models[0], results, passage=passage)
