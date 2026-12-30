#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec ./run.sh chat --model models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf \
    --reserve 512 --small --tokens 128 "$@"
