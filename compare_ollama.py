"""Compare CPU inference on one local GGUF. No Ollama pull or global import."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
from statistics import median
import subprocess
import tempfile
import time
from urllib.request import Request, urlopen
from contextlib import contextmanager

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import psutil
from engine.inference import Engine
from engine.hardware import identity
from engine.quantization import inspect
from engine.scheduler import ROOT, Config
from engine.memory_manager import admit, MiB

RESULTS = ROOT/"benchmark/results"
MODEL = ROOT/"models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"
NAME = "forgellm-bench"
# Alternate initial tokens so Ollama cannot reuse the warm-up prefix.
PROMPTS = [
    "Once upon a time, there was a little girl named Lily. She loved to play outside in the park. One day,",
    "def merge_sorted(left, right):\n    \"\"\"Merge two sorted lists without calling sorted.\"\"\"\n    result = []\n",
    "Explain how a computer stores numbers in binary, with examples. A binary number is",
]
WARM = "The first ten prime numbers are"


def rss(proc):
    """Sum sampled working sets. Shared pages may be counted twice."""
    total = 0
    for p in [proc, *proc.children(recursive=True)]:
        try:
            total += p.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total/MiB


@contextmanager
def server(exe, model, digest, log):
    # Separate home, port, keys, and model store. Hard-link the verified bytes
    # into Ollama's content-addressed store without another GB of disk use.
    with tempfile.TemporaryDirectory(dir=RESULTS, prefix="local-ollama-") as tmp:
        home = Path(tmp)
        store = home/"models"
        (store/"blobs").mkdir(parents=True)
        (store/"blobs"/("sha256-"+digest)).hardlink_to(model)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            addr = f"127.0.0.1:{sock.getsockname()[1]}"
        env = dict(os.environ, USERPROFILE=tmp, HOME=tmp, OLLAMA_HOST=addr,
                   OLLAMA_MODELS=str(store), OLLAMA_NO_CLOUD="1", OLLAMA_NOPRUNE="1",
                   OLLAMA_NUM_PARALLEL="1", OLLAMA_KV_CACHE_TYPE="f16",
                   OLLAMA_MAX_LOADED_MODELS="1", OLLAMA_VULKAN="0")

        def call(route, body=None):
            req = Request("http://"+addr+"/api/"+route,
                          None if body is None else json.dumps(body).encode(),
                          {"Content-Type": "application/json"})
            try:
                return urlopen(req, timeout=180)
            except Exception as exc:
                if hasattr(exc, "read"):
                    raise RuntimeError(exc.read().decode(errors="replace")) from exc
                raise

        with log.open("wb") as output:
            child = subprocess.Popen([str(exe), "serve"], env=env, cwd=tmp,
                                     stdout=output, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic()+20
                while True:
                    if child.poll() is not None:
                        raise RuntimeError(f"Ollama failed to start; see {log}")
                    try:
                        with call("version") as response:
                            version = json.load(response)["version"]
                        break
                    except OSError:
                        if time.monotonic() > deadline:
                            raise
                        time.sleep(.15)
                with call("create", dict(model=NAME, stream=False,
                          files={model.name: "sha256:"+digest})) as response:
                    result = json.load(response)
                    if result.get("status") != "success":
                        raise RuntimeError(result)
                yield call, psutil.Process(child.pid), version
            finally:
                # Release only this private runner, never an existing service.
                if child.poll() is None:
                    try:
                        call("generate", dict(model=NAME, keep_alive=0)).close()
                    except (OSError, RuntimeError):
                        pass
                    child.terminate()
                    child.wait(timeout=10)


def run_stream(source):
    # Use the same wall-clock definition for both paths. The first sampled
    # token belongs to prefill; the rest span first-to-last visible output.
    start = time.perf_counter()
    times, parts = [], []
    for text in source:
        if text:
            times.append(time.perf_counter()-start)
            parts.append(text)
    return dict(text="".join(parts), ttft_s=times[0] if times else None,
                decode_s=times[-1]-times[0] if times else 0,
                chunks=len(parts), elapsed_s=time.perf_counter()-start)


def forge(e, prompt, length):
    row = run_stream(e.stream(prompt, length, 0, seed=42))
    return dict(**row, tokens=len(e.tokens), prompt_tokens=e.stats["prompt_tokens"],
                reused=e.stats["reused"], native_tps=e.stats["generation_tps"])


def ollama(call, cfg, prompt, length):
    options = dict(seed=42, temperature=0, repeat_penalty=1., num_ctx=cfg.context,
                   num_predict=length, num_thread=cfg.threads, num_gpu=0, num_batch=cfg.batch)
    done = {}

    def chunks():
        with call("generate", dict(model=NAME, prompt=prompt, raw=True, stream=True,
                                   keep_alive="5m", options=options)) as response:
            for line in response:
                event = json.loads(line)
                if event.get("error"):
                    raise RuntimeError(event["error"])
                if event.get("done"):
                    done.update(event)
                yield event.get("response", "")

    row = run_stream(chunks())
    return dict(**row, tokens=done.get("eval_count", 0), prompt_tokens=done.get("prompt_eval_count", 0), reused=None,
                native_tps=done["eval_count"]*1e9/done["eval_duration"] if done.get("eval_duration") else None)


def report(folder, info, rows):
    (folder/"raw.json").write_text(json.dumps(dict(**info, runs=rows), indent=2), encoding="utf8")
    with (folder/"runs.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# ForgeLLM vs Ollama", "", f"{info['model']} · {info['hardware']['cpu']} · CPU only",
             f"Ollama {info['ollama']} · {info['hardware']['binding']}",
             f"SHA-256: `{info['sha256']}`", "",
             "Three rotating raw prompts, two warm-ups per engine, greedy sampling, seed 42.",
             f"Threads {info['threads']}, context 512, batch 16, {info['length']} output tokens.",
             "", "| Engine | Median generation tok/s | First-use TTFT (ms) | Repeated TTFT (ms) | Median total (s) | Max sampled RSS (MiB) |",
             "|---|---:|---:|---:|---:|---:|"]
    speeds = []
    groups = [[r for r in rows if r["engine"] == name] for name in ("ForgeLLM", "Ollama")]
    lines.insert(7, f"First engine: {rows[0]['engine']}.")
    for group in groups:
        valid = [r for r in group if r["wall_tps"] is not None]
        if not valid:
            lines.append(f"| {group[0]['engine']} | incomplete | — | — | — | — |")
            continue
        speed = median(r["wall_tps"] for r in valid)
        speeds.append(speed)
        def ttft(phase):
            values = [r["ttft_s"]*1000 for r in valid if r["phase"]==phase]
            return f"{median(values):.1f}" if values else "—"
        lines.append(f"| {group[0]['engine']} | {speed:.2f} | {ttft('first')} | {ttft('repeat')} "
                     f"| {median(r['elapsed_s'] for r in valid):.3f} | {max(r['rss_MiB'] for r in group):.1f} |")
    pairs = list(zip(*groups))
    matches = sum(a["text"] == b["text"] for a,b in pairs)
    lines.extend(["", f"Exact output matches: {matches}/{len(pairs)}."])
    if (len(speeds) == 2 and all(r["wall_tps"] is not None for r in rows)
            and all(a["prompt_tokens"] == b["prompt_tokens"] for a,b in pairs)):
        lines.append(f"Ratio of generation medians for this run only: {(speeds[0]/speeds[1]-1)*100:+.1f}%.")
        wins = sum(a["wall_tps"]>b["wall_tps"] for a,b in pairs)
        lines.append(f"ForgeLLM was faster in {wins}/{len(pairs)} prompt pairs. "
                     "A single sequential run cannot establish a repeatable speed advantage.")
        if matches < len(pairs):
            lines.append("Different continuations were timed. Check the identical-output subset below.")
    else:
        lines.append("Unequal token counts or missing timing; no overall speed comparison.")
    # Diverging continuations change the workload. Show the matched subset
    # alongside all trials so a headline median cannot hide that difference.
    equal = [(a,b) for a,b in pairs if a["text"] == b["text"] and
             a["wall_tps"] and b["wall_tps"] and a["prompt_tokens"] == b["prompt_tokens"]]
    if equal:
        lines.append(f"Identical-output pairs only ({len(equal)}): ForgeLLM "
                     f"{median(a['wall_tps'] for a,b in equal):.2f} tok/s, Ollama "
                     f"{median(b['wall_tps'] for a,b in equal):.2f} tok/s.")
    lines += ["", "| Prompt | ForgeLLM tok/s | Ollama tok/s | Exact matches |",
              "|---|---:|---:|---:|"]
    for i, label in enumerate(("Story", "Python merge", "Binary explanation")):
        subset = [(a,b) for a,b in pairs if a["prompt_id"] == i and a["wall_tps"] and b["wall_tps"]]
        if subset:
            lines.append(f"| {label} | {median(a['wall_tps'] for a,b in subset):.2f} "
                         f"| {median(b['wall_tps'] for a,b in subset):.2f} "
                         f"| {sum(a['text']==b['text'] for a,b in subset)}/{len(subset)} |")
    lines.extend(["", "Generation = (output tokens − 1) / seconds between first and last nonempty streamed chunks.",
                  "ForgeLLM runs in-process; Ollama includes localhost HTTP streaming. Chunks may group tokens.",
                  "RSS samples before/after each request sum server and runner for Ollama, excluding the client.",
                  "Loading is excluded. Sequential runs can be affected by heat and background activity.",
                  "See raw.json for all prompts, output text, token counts and engine-specific rates."])
    text = "\n".join(lines)
    (folder/"comparison.md").write_text(text, encoding="utf8")
    # The Windows console may be cp1252. Preserve Unicode in the saved report.
    print(text.replace("−", "-").replace("·", "/").replace("—", "-"), folder, sep="\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--ollama-first", action="store_true", help="Reverse engine order to check thermal bias")
    p.add_argument("--ollama", default=shutil.which("ollama") or
                   str(Path(os.environ.get("LOCALAPPDATA", ""))/"Programs/Ollama/ollama.exe"))
    args = p.parse_args()
    if not 2 <= args.tokens <= 256 or args.rounds < 1:
        p.error("Use 2–256 tokens and at least one round.")
    cfg = Config(reserve=512, batch=16, micro=16, cache_mib=8)
    meta = inspect(args.model)
    admit(meta, cfg)
    folder = RESULTS/f"vs-ollama-{time.time_ns()}"
    folder.mkdir(parents=True)
    print(folder, flush=True)
    with args.model.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    info = dict(model=args.model.name, hardware=identity(), sha256=digest, prompts=PROMPTS,
                length=args.tokens, threads=cfg.threads)
    rows = []

    def bench(name, proc, generate):
        print("Warming", name, flush=True)
        generate(WARM, 16)
        generate("Computers store information as sequences of bits. For example,",16)
        for i, prompt in enumerate(PROMPTS*args.rounds):
            if psutil.virtual_memory().available < cfg.reserve*MiB:
                raise MemoryError("System memory reserve reached")
            before = rss(proc)
            row = generate(prompt, args.tokens)
            valid = row["tokens"] == args.tokens and row["decode_s"] > 0
            row.update(engine=name, phase="first" if i<len(PROMPTS) else "repeat",
                       prompt_id=i%len(PROMPTS), rss_MiB=max(before, rss(proc)),
                       wall_tps=(args.tokens-1)/row["decode_s"] if valid else None)
            rows.append(row)
            print(name, i+1, row["tokens"], "tokens", row["wall_tps"], "tok/s", flush=True)
            (folder/"partial.json").write_text(json.dumps(rows, indent=2), encoding="utf8")

    def local():
        engine = Engine(meta, cfg)
        try:
            bench("ForgeLLM", psutil.Process(), lambda prompt, n: forge(engine, prompt, n))
        finally:
            engine.close()

    def external():
        # Budget full file residency for Ollama, which may disable mmap.
        admit(dict(meta,dense_pass_bytes=meta["bytes"]), cfg)
        with server(args.ollama, args.model, digest, folder/"ollama.log") as (call, proc, version):
            info["ollama"] = version
            bench("Ollama", proc, lambda prompt, n: ollama(call, cfg, prompt, n))
            with call("ps") as response:
                info["ollama_runtime"] = json.load(response)
            if any(m.get("size_vram", 0) for m in info["ollama_runtime"]["models"]):
                raise RuntimeError("Ollama used GPU memory; refusing a CPU-only comparison")
    for run in ((external,local) if args.ollama_first else (local,external)):
        run()
    report(folder, info, rows)
    (folder/"partial.json").unlink()


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, MemoryError, ValueError) as exc:
        raise SystemExit(f"Benchmark stopped: {exc}")
