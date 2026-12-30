#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p models benchmark/results
"${PYTHON:-python3}" -c 'import sys; assert sys.version_info >= (3,11), "Python 3.11+ required"'
"${PYTHON:-python3}" -m venv .linux-venv
.linux-venv/bin/python -m pip install -r requirements.txt
.linux-venv/bin/python build.py
