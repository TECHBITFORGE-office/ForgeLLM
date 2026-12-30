"""Paired custom-kernel trials on one resident model; no downloads or extra copies."""
from statistics import median
import json
import os
import argparse
from time import time_ns
from backends.native import library
from benchmark.benchmark import trial
from compare_ollama import MODEL, PROMPTS, RESULTS
from engine.inference import Engine
from engine.quantization import inspect
from engine.scheduler import Config


def main():
    parser = argparse.ArgumentParser()
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--workers",action="store_true",help="Compare per-call vs persistent workers on SIMD")
    experiment.add_argument("--tile",action="store_true",help="Compare SIMD scales with AVX2 tiled matrix products")
    experiment.add_argument("--dynamic",action="store_true",help="Compare static and shared row scheduling")
    args = parser.parse_args()
    workers = args.workers
    if workers and os.name!="nt":
        parser.error("--workers tests the experimental Windows thread pool only")
    meta = inspect(MODEL)
    cfg = Config(reserve=512,batch=16,micro=16)
    binaries = {}
    for version in ("0","1"):
        os.environ["FORGE_FAST"] = str(1+int(version)) if args.tile else ("1" if workers else version)
        if args.dynamic:
            os.environ["FORGE_FAST"] = str(2+int(version))
        binaries[version] = library()
    engine = Engine(meta,cfg)
    results = []
    try:
        # Warm the CPU and touch mapped pages before either timed variant.
        for v in binaries:
            engine.model.dll = binaries[v]
            if workers:
                engine.model.pooled = v=="1"
            trial(engine,16,"A programming language is")
        for i,prompt in enumerate(PROMPTS*2):
            pair = {}
            # Alternate order between repetitions to reduce thermal bias.
            for v in ("01" if i%2==0 else "10"):
                engine.model.dll = binaries[v]
                if workers:
                    engine.model.pooled = v=="1"
                row = trial(engine,24,prompt)
                pair[v] = row
                print(i,v,round(row["generation_tps"],2),round(row["ttft_s"],3),flush=True)
            results.append(pair)
            if pair["0"]["tokens"]!=pair["1"]["tokens"]:
                print("Greedy outputs diverged; reject candidate.")
                break
    finally:
        engine.close()
    verified = len(results)==6 and all(r["0"]["tokens"]==r["1"]["tokens"] and
                                         len(r["0"]["tokens"])==24 for r in results)
    ratios = [r["1"]["generation_tps"]/r["0"]["generation_tps"] for r in results]
    summary = dict(experiment="dynamic" if args.dynamic else "tile" if args.tile else ("workers" if workers else "SIMD"),
                   verified=verified, median_speed_ratio=median(ratios),
                   median_ttft_ratio=median(r["1"]["ttft_s"]/r["0"]["ttft_s"] for r in results),
                   median_elapsed_ratio=median(r["1"]["elapsed_s"]/r["0"]["elapsed_s"] for r in results),
                   faster_pairs=sum(x>1 for x in ratios), pairs=len(ratios))
    path = RESULTS/f"cpu-paired-{time_ns()}.json"
    path.write_text(json.dumps(dict(**summary,model=meta,prompts=PROMPTS,runs=results),indent=2))
    print(summary,path)


if __name__=="__main__":
    try:
        main()
    except (MemoryError,RuntimeError,OSError) as exc:
        raise SystemExit(f"CPU calibration stopped: {exc}")
