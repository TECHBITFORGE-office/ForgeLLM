"""Coordinate search with separate prompt/decode objectives and a final replay."""
from dataclasses import replace, asdict
import psutil
from benchmark.benchmark import measure, store
from engine.scheduler import save, select


def run(meta, base, repeats=3, length=32, tune=False, kernels=False):
    rows = []
    reference = None
    def test(label, cfg, reuse=False):
        nonlocal reference
        print(label, cfg, flush=True)
        row = measure(meta, cfg, repeats, length, reuse)
        row["stage"] = label
        if reference is None:
            reference = row["runs"][0]["tokens"]
        row["verified"] = (row["complete"] and row["config"] == asdict(cfg) and
                           all(r["tokens"] == reference for r in row["runs"]))
        speed = row["median"]["generation_tps"]
        baseline = rows[0]["median"]["generation_tps"] if rows else speed
        row["gain_pct"] = 100*(speed/baseline-1) if baseline and row["verified"] else None
        rows.append(row)
        print("median:", row["median"], "verified:", row["verified"], flush=True)
        return row

    first = test("baseline", base)
    best = base
    bestrow = first
    if tune and not first["verified"]:
        raise ValueError("Baseline ended early or varied; shorten --tokens before tuning")
    if not tune:
        cached = test("warm prefix", base, True)
        if cached["verified"]:
            cached["ttft_reduction_pct"] = 100*(1-cached["median"]["ttft_s"]/first["median"]["ttft_s"])
        chosen = select(meta, base)
        if chosen != base:
            bestrow = test("saved", chosen)
        return store(meta, rows)

    def stage(name, candidates, metric, higher=True):
        nonlocal best, bestrow
        for cfg in candidates:
            if cfg == best:
                continue
            try:
                row = test(name, cfg)
            except (MemoryError, ValueError, RuntimeError) as exc:
                print("Skipped:", exc)
                continue
            if not row["verified"]:
                continue
            ratio = row["median"][metric]/bestrow["median"][metric]
            if (ratio > 1.02 if higher else ratio < .98):
                best, bestrow = cfg, row

    counts = [n for n in (2, 3, 4, 6, 8) if n <= psutil.cpu_count()]
    stage("decode", [replace(best, threads=n) for n in counts], "generation_tps")
    stage("prefill", [replace(best, prompt_threads=n) for n in counts], "prompt_tps")
    stage("batch", [replace(best, batch=b, micro=u) for b, u in
                    [(32, 16), (64, 32), (128, 32), (128, 64)]], "prompt_tps")
    # Require an actual decode gain with identical tokens. A high acceptance
    # rate alone cannot justify the extra CPU time of prompt lookup.
    control = test("no drafts", best)
    spec = replace(best, speculate=True)
    candidate = test("drafts", spec)
    timings = None
    if kernels:
        # LLVM has a significant RAM cost; only load on explicit opt-in.
        from kernels.numba_kernels import calibrate
        timings = calibrate()
        if timings["numba_lookup_ns"] < timings["numpy_lookup_ns"]:
            compiled = replace(spec, compiled=True)
            result = test("compiled drafts", compiled)
            if (result["verified"] and result["median"]["generation_tps"] >
                    candidate["median"]["generation_tps"]*1.02):
                spec, candidate = compiled, result
    if (candidate["verified"] and candidate["median"]["accepted"] and
            candidate["median"]["generation_tps"] > control["median"]["generation_tps"]*1.02):
        best = spec
    # Fresh control to reduce the impact of warm-up, background work and heat.
    control = test("replay baseline", base)
    final = test("replay candidate", best)
    if (not final["verified"] or not control["verified"] or
            final["median"]["generation_tps"] <= control["median"]["generation_tps"] or
            final["median"]["elapsed_s"] >= control["median"]["elapsed_s"]):
        best = base
    save(meta, best)
    return store(meta, rows, selected=asdict(best), kernels=timings)
