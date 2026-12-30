"""Explicit, resumable download of the user-selected official Qwen model."""
import hashlib
import argparse
from pathlib import Path
import subprocess

target = Path(__file__).parent / "models/qwen2.5-coder-7b-instruct-q3_k_m.gguf"
url = "https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/" + target.name
size = 3808391104
digest = "ff5c64615cf8a44651d208e9d8da1f753feefc21605e6c1ee67957aa77257c3c"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", action="store_true", help="Download the official 1.5B Q4_K_M file")
    if parser.parse_args().small:
        target = target.with_name("qwen2.5-coder-1.5b-instruct-q4_k_m.gguf")
        url = "https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/" + target.name
        size = 1117320768
        digest = "cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046"
    # Never publish an incomplete file to model selection. Resume only when
    # the server confirms the requested byte offset.
    target.parent.mkdir(exist_ok=True)
    part = target.with_suffix(".part")
    if target.exists():
        raise SystemExit("Already present; refusing to overwrite.")
    if not part.exists() or part.stat().st_size < size:
        # Windows 11 ships curl. -C - resumes after a network interruption;
        # exponential retry backoff gives the DNS resolver time to recover.
        subprocess.run(["curl", "-fsSL", "--retry", "12", "--retry-all-errors",
                        "--speed-limit", "1024", "--speed-time", "30", "-C", "-",
                        "-o", str(part), url+"?download=true"], check=True)
    with part.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise SystemExit("Incomplete or corrupt download; left .part for inspection")
    part.rename(target)
    print("Verified", target, digest)
