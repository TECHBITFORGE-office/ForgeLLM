"""Offline command line. Model paths are explicit or chosen from models/."""
import argparse
import json
from pathlib import Path
from rich.console import Console
from rich.live import Live
from rich.text import Text
from engine.inference import Engine
from engine.memory_manager import process, MiB, estimate
from engine.quantization import inspect
from engine.scheduler import ROOT, Config, select
from engine.optimizer import run


def chat(engine, args):
    console = Console()
    history = []
    console.print("ForgeLLM  /reset  /quit", engine.cfg)
    while True:
        try:
            line = console.input("[bold cyan]you> [/]").strip()
        except EOFError:
            return
        if line == "/quit":
            return
        if line == "/reset":
            history.clear()
            engine.reset()
            continue
        if not line:
            continue
        turns = history + [dict(role="user", content=line)]
        answer = ""
        try:
            # Rich redraws at a fixed cadence. Keep user/model text literal.
            with Live(console=console, refresh_per_second=8) as live:
                for piece in engine.stream(engine.prompt(turns), args.tokens,
                                           args.temperature, args.top_p, args.seed):
                    answer += piece
                    speed = engine.stats["generation_tps"]
                    live.update(Text(answer + f"\n{speed:.2f} tok/s  {process.memory_info().rss/MiB:.0f} MiB"))
            console.print()
            history = turns + [dict(role="assistant", content=answer)]
        except ValueError as exc:
            console.print(str(exc))


def main():
    p = argparse.ArgumentParser(prog="ForgeLLM")
    p.add_argument("command", choices=["detect", "inspect", "benchmark", "optimize", "chat",
                                        "serve", "compare", "kernels"])
    p.add_argument("--model", type=Path)
    p.add_argument("--against", type=Path, nargs="+")
    p.add_argument("--context", type=int, choices=[512, 1024, 2048], default=512)
    p.add_argument("--reserve", type=int, default=1024, help="system reserve in MiB")
    p.add_argument("--limit", type=int, default=4768, help="process limit in MiB")
    p.add_argument("--kv", choices=["f16", "q8_0", "q4_0"], default="f16")
    p.add_argument("--truncate", action="store_true")
    p.add_argument("--cache-mib", type=int, default=0, help="RAM budget for prior prompt KV snapshots")
    p.add_argument("--small", action="store_true", help="Start with batch 16 unless tuned or overridden")
    p.add_argument("--threads", type=int)
    p.add_argument("--prompt-threads", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--micro", type=int)
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--temperature", type=float, default=.7)
    p.add_argument("--top-p", type=float, default=.95)
    p.add_argument("--seed", type=int)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--baseline", action="store_true", help="ignore saved profile in chat/serve")
    p.add_argument("--test-numba", action="store_true", help="include LLVM lookup in optimize")
    args = p.parse_args()
    if args.command == "kernels":
        from kernels.numba_kernels import calibrate
        print(json.dumps(calibrate(), indent=2))
        return
    if not args.model:
        paths = sorted((ROOT/"models").glob("*.gguf"))
        if not paths:
            p.error("Place a GGUF in models/ or specify --model")
        for i, path in enumerate(paths, 1):
            print(i, path.name)
        choice = int(input("Model number: "))
        if not 1 <= choice <= len(paths):
            p.error("Invalid model number")
        args.model = paths[choice-1]
    if not (0 <= args.temperature <= 2 and 0 < args.top_p <= 1):
        p.error("Invalid sampling parameters")
    meta = inspect(args.model)
    manual = {k: getattr(args, k) for k in ("threads", "prompt_threads", "batch", "micro")
              if getattr(args, k) is not None}
    defaults = dict(batch=16, micro=16) if args.small else {}
    cfg = Config(context=args.context, kv=args.kv, reserve=args.reserve, limit=args.limit,
                 truncate=args.truncate, cache_mib=args.cache_mib, **(defaults | manual))
    if args.command == "inspect":
        print(json.dumps(dict(**meta, memory_bytes=estimate(meta, cfg)), indent=2))
    elif args.command in ("benchmark", "optimize"):
        print(run(meta, cfg, args.repeats, args.tokens, args.command == "optimize", args.test_numba))
    elif args.command == "compare":
        from benchmark.benchmark import compare
        if not args.against:
            p.error("Specify --against other.gguf ...")
        print(compare([meta, *map(inspect, args.against)], cfg, args.repeats, args.tokens))
    else:
        engine = Engine(meta, cfg if manual or args.baseline else select(meta, cfg))
        try:
            if args.command == "chat":
                chat(engine, args)
            else:
                import uvicorn
                from interface.api import create
                uvicorn.run(create(engine), host="127.0.0.1", port=args.port)
        finally:
            engine.close()
