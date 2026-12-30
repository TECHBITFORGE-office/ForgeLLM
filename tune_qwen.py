"""Compare decode thread counts on the same resident Qwen model."""
from dataclasses import replace
import json
from statistics import median
from time import time_ns
import psutil
from compare_ollama import MODEL, PROMPTS, RESULTS, WARM
from benchmark.benchmark import trial
from engine.inference import Engine
from engine.quantization import inspect
from engine.scheduler import Config


def main():
    cfg = Config(reserve=512,batch=16,micro=16)
    engine = Engine(inspect(MODEL),cfg)
    path = RESULTS/f"qwen-threads-{time_ns()}.json"
    rows = []
    try:
        trial(engine,8,WARM)
        counts = list(dict.fromkeys([cfg.threads, min(6,psutil.cpu_count()), psutil.cpu_count()]))
        for i,prompt in enumerate(PROMPTS):
            expected = None
            for threads in counts[i:]+counts[:i]:
                engine.cfg = engine.model.cfg = replace(cfg,threads=threads)
                row = trial(engine,32,prompt)
                if expected is None:
                    expected = row["tokens"]
                if row["tokens"]!=expected or len(expected)!=32:
                    raise RuntimeError("Incomplete or divergent token sequence")
                rows.append(dict(threads=threads,prompt=prompt,**row))
                print(threads,round(row["generation_tps"],2),round(row["peak_rss_MiB"],1),flush=True)
        for n in counts:
            print(n,"threads median tok/s",median(r["generation_tps"] for r in rows if r["threads"]==n))
    finally:
        engine.close()
        path.write_text(json.dumps(rows,indent=2))
        print(path)


if __name__=="__main__":
    main()
