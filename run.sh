#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .linux-venv/bin/python ]]; then
    echo "Run ./setup.sh first." >&2
    exit 1
fi
if (( $# == 0 )); then set -- chat; fi
exec .linux-venv/bin/python main.py "$@"
