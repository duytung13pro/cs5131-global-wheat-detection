#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

BIN=.venv/bin; [ -d .venv/Scripts ] && BIN=.venv/Scripts

$BIN/kaggle competitions download -c global-wheat-detection -p data
$BIN/python -m zipfile -e data/global-wheat-detection.zip data
rm data/global-wheat-detection.zip