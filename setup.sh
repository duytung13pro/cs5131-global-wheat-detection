#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PY=$(command -v python3 || command -v python)
"$PY" -m venv .venv
BIN=.venv/bin; [ -d .venv/Scripts ] && BIN=.venv/Scripts

$BIN/python -m pip install -q -r requirements.txt
[ -f data/train.csv ] || ./download_data.sh
$BIN/python -m pytest -q